# SPDX-License-Identifier: GPL-3.0-only
"""Unquantized MoE on gfx1151.

moe_pad: expert weights get a padded row pitch. Packed rows of 2048 / 512 bf16
are 4 KiB / 1 KiB apart, so the rows a GEMM tile reads together camp on the
same DRAM channels (1.2-1.45x on Triton's fused_moe at prefill sizes). vLLM's
own VLLM_ROCM_MOE_PADDING copies the padded view back into the packed
storage (#46009), which undoes it; here each layer's experts are copied into
padded storage after loading, before vLLM sets up the kernel (and before
CUDA graphs capture the address). Padding at create_weights instead made
LFM2.5's real checkpoint load take 15+ GB more host memory.

moe_gemm: both expert GEMMs run torch.ops.strix.moe_gemm_bf16 (at bandwidth
up to ~1k tokens, ~30 TFLOPS at prefill sizes), with the gate nonlinearity
(SiLU, or GELU-tanh for gemma-4's `gelu_pytorch_tanh`) fused into the w13
epilogue; configurations it does not cover stay on vLLM's TritonExperts.

moe_w4a16: the same two GEMMs for compressed-tensors int4 experts
(torch.ops.strix.moe_gemm_w4a16). The quantized MoE method and its experts
class are not CustomOps, so register() rebinds the module global that vLLM's
WNA16 oracle resolves (`int_wna16.TritonWNA16Experts`); only the TRITON
backend (symmetric uint4, group 32/64/128, bf16 scales, no zero point) is
hooked.

moe_w8a8_decode: compressed-tensors int8 W8A8 experts (Qwen3.6-35B-A3B-INT8-W8A8)
at decode sizes, <= 16 tokens: torch.ops.strix.moe_w8a8_decode streams each
touched expert once for all of its tokens with the checkpoint's own arithmetic
(int8 activations per token, exact int32 sums, per-channel scales), the
silu-and-mul fused into w13. Each kernel quantizes its input rows itself with
vLLM's per_token_quant_int8 rule (the experts class defers the prepare step's
quantization), so stock's two quantize launches go. Larger batches stay on
vLLM's Triton int8 path, prefill batches take moe_w8a8_prefill.

moe_fp8_decode: the same routing for FP8 experts whose two GEMMs both run raw
(torch.ops.strix.moe_decode mode "fp8_raw"), in moe_gemm_fp8_raw's arithmetic
(exact fp16 weights, scale on fp32 partial sums), at 1-8 tokens
(STRIX_MOE_FP8_DECODE_MAX_TOKENS). bf16 experts and bf16-staged FP8 GEMMs
measured slower on it than on the GEMM paths and stay there.

moe_w4a16_decode (architecture-gated): the same routing for int4 WNA16 experts
at the Qwen3.8-Flash-Next shapes (moe_decode mode "w4"): exact (q - 8) bf16
weights, fp32 dot2 sums per 32-k slice, the group scale on the slice sum, up to
STRIX_MOE_W4_DECODE_MAX_TOKENS (16) tokens; larger batches keep
moe_gemm_w4a16.

moe_w4a8 (prefill, architecture-gated): int8 activations per (row, 128-group)
on the iu8 WMMA (moe_gemm_w4a8).
"""

import functools
import os

import torch

from strix_vllm import (
    disabled,
    fp16_activations_ok,
    fp16_intermediate_unsafe,
    model_gate,
)

ROW_PAD = 64  # elements; (K + 64) * 2 bytes has a small power-of-two factor


def strix_blocks(num_tokens: int) -> tuple[int, int]:
    """(block_m, block_n) for both GEMMs, from bench/kernels/moe_gemm.py on
    Qwen3.6-35B-A3B shapes. Both GEMMs share one alignment, so one block_m."""
    if num_tokens <= 2:
        return 32, 64
    if num_tokens <= 1024:
        return 64, 128
    return 128, 128


# Prefill batches whose mean rows per expert (tokens * top_k / E) is at most
# this take 64-row blocks (rows_blocks): moe_align pads every expert to a
# multiple of block_m, so 128-row blocks at 64 rows per expert (Qwen3.6-35B-A3B
# at a 2k chunk) are half padding. 0 keeps strix_blocks' tile.
_BM64_ROWS = int(os.environ.get("STRIX_MOE_BM64_ROWS", "64"))


def rows_blocks(num_tokens: int, top_k: int, num_experts: int) -> tuple[int, int]:
    """strix_blocks, but above 1024 tokens the 64x128 tile while the mean rows
    per expert stay at or below _BM64_ROWS. Only E / top_k = 32 reaches it
    past 1024 tokens (Qwen3.6-35B-A3B: E 256, top-8, up to 2048 tokens);
    gemma-4-26B-A4B and LFM2.5-24B-A2B (E / top_k = 16) cross 64 rows at 1024
    tokens, where strix_blocks already switches."""
    bm, bn = strix_blocks(num_tokens)
    if bm == 128 and num_experts > 0 and num_tokens * top_k <= _BM64_ROWS * num_experts:
        return 64, 128
    return bm, bn


def bf16_blocks(num_tokens: int, top_k: int, num_experts: int) -> tuple[int, int]:
    """(block_m, block_n) for moe_gemm_bf16: strix_blocks.
    rows_blocks' 64x128 tile loses for bf16: Qwen3.6-35B-A3B at 2048 tokens,
    bench 8.73 ms (64x128) vs 8.45 ms (128x128), in the model 2k prefill
    0.60-0.61 s vs 0.57-0.58 s."""
    return strix_blocks(num_tokens)


# Raw FP8 expert tiles per model, keyed by the w13 (n, k):
# [(max tokens, block_m, block_n)], from bench/kernels/moe_fp8.py --raw with the
# model's E / top-k / activation and its row padding. Shapes not listed take
# the Qwen3.6-35B-A3B-FP8 table in fp8_raw_blocks.
_FP8_RAW_BLOCKS: dict[tuple[int, int], list[tuple[int, int, int]]] = {
    # gemma-4-26B-A4B FP8 (E=128, top-8, gelu, per-channel, unpadded): 64x128
    # is 4 % ahead of 64x64 at 1k tokens and 128x128 3 % ahead at 4k. End to
    # end (same session), 128x128 from 1025 tokens: 2k prefill 0.587 s vs
    # 0.60 s with 64x128 up to 2048, 8k 2.24 s vs 2.32 s.
    (1408, 2816): [(64, 16, 64), (256, 32, 64), (1024, 64, 128), (1 << 62, 128, 128)],
    # LFM2.5-24B-A2B FP8 (E=64, top-4, block, padded): 64x64 from 16 tokens,
    # 64x128 from 1k (2 % ahead of 64x64).
    (3072, 2048): [(4, 16, 64), (64, 64, 64), (256, 32, 64), (1 << 62, 64, 128)],
}


def fp8_raw_blocks(num_tokens: int, n: int = 0, k: int = 0) -> tuple[int, int]:
    """Tiles for the fp16-activation FP8 kernel (moe_gemm_fp8_raw), from
    bench/kernels/moe_fp8.py --raw (cold weights, padded rows): its cheaper
    weight decode lets the mid-size tiles win from a few tokens up, and a
    narrower tile than the bf16-staging kernel's 128x128 at prefill sizes.
    (n, k) is the w13 shape; models in _FP8_RAW_BLOCKS carry their own rows."""
    for max_tokens, bm, bn in _FP8_RAW_BLOCKS.get((n, k), ()):
        if num_tokens <= max_tokens:
            return bm, bn
    if num_tokens <= 8:
        return 16, 64
    if num_tokens <= 1024:
        return 64, 64
    return 64, 128


def fp8_blocks(num_tokens: int) -> tuple[int, int]:
    """(block_m, block_n) for the FP8 expert GEMMs, from bench/kernels/moe_fp8.py
    (cold weights, padded rows, Qwen3.6-35B-A3B-FP8). Decode is a weight
    stream: 16x64 reaches ~205 GB/s up to 256 tokens (every expert active), 32x64
    wins to 1k tokens, and prefill sizes want the 128x128 tile."""
    if num_tokens <= 256:
        return 16, 64
    if num_tokens <= 1024:
        return 32, 64
    return 128, 128


# Bytes added to each FP8 expert weight row. Rows whose pitch is a multiple of
# 512 B (K = 2048 for w13, 512 for w2) land on the same DRAM channels in
# lockstep: Qwen3.6-35B-A3B-FP8's w13 GEMM streamed 38 GB/s at one token and 4.5x
# that with a 16-byte pad (bench/kernels/moe_fp8.py --pad). 16 keeps the
# 16-byte vector loads aligned.
FP8_ROW_PAD = 16


def _pad_fp8_rows(w: torch.Tensor) -> torch.Tensor:
    """[E, N, K] float8 -> the same values as a view of [E, N, K + pad]."""
    if (
        w.dim() != 3
        or w.dtype != torch.float8_e4m3fn
        or w.size(2) % 512
        or w.stride(1) != w.size(2)
    ):
        return w
    e, n, k = w.shape
    buf = torch.empty((e, n, k + FP8_ROW_PAD), dtype=w.dtype, device=w.device)
    out = buf[:, :, :k]
    out.copy_(w)
    return out


def _pad_int8_rows(w: torch.Tensor) -> torch.Tensor:
    """[E, N, K] int8 experts -> the same values as a view of [E, N, K + 16]
    when K % 512 == 0 (FP8_ROW_PAD's reason: every row of a GEMM tile is read
    at the same k, and 512 B-multiple pitches put them on the same DRAM
    channels). moe_gemm_w8a8, moe_w8a8_decode and Triton all take the pitch."""
    if w.dim() != 3 or w.dtype != torch.int8 or w.size(2) % 512 or w.stride(1) != w.size(2):
        return w
    e, n, k = w.shape
    buf = torch.empty((e, n, k + FP8_ROW_PAD), dtype=w.dtype, device=w.device)
    out = buf[:, :, :k]
    out.copy_(w)
    return out


# int4 experts, (w13 n, k) -> [(max tokens, block_m, block_n)], from
# bench/kernels/moe_wna16.py. Qwen3.8-Flash-Next (E=512, top-10, inter 640,
# group 128): 16x64 is ~2x the 32x64/64x128 tiles up to 256 tokens (only
# ~3 rows per expert). Past 4k tokens the bench's uniform routing favors
# 64x256, but the model's skewed routing does not: in a 16k-token prefill
# 128x128 takes 3.26 s of expert GEMM against 3.40 s for 64x256.
_WNA16_BLOCKS: dict[tuple[int, int], list[tuple[int, int, int]]] = {
    (1280, 2560): [
        (256, 16, 64),
        (1024, 32, 64),
        (2048, 64, 256),
        (1 << 62, 128, 128),
    ],
}


def wna16_blocks(num_tokens: int, n: int, k: int) -> tuple[int, int]:
    for max_tokens, bm, bn in _WNA16_BLOCKS.get((n, k), ()):
        if num_tokens <= max_tokens:
            return bm, bn
    return strix_blocks(num_tokens)


# (n, k) -> the fewest rows at which moe_gemm_bf16 beat vLLM's Triton expert
# GEMM on gfx1151. Rows are tokens for w13 and tokens * top_k for w2; a
# missing key means "no measured floor", i.e. the strix kernel is taken.
# Measured on gemma-4-26B-A4B bf16, whole step, 2k context, 128 steps, with
# moe_pad on both sides (bench/model/profile_model.py, profiles/moe-gate): strix is
# 11% slower at batch 1 and 6% at batch 2, then 23% faster at 4, parity at 8,
# and faster at 16/32/64. Triton wins only in the tiny range where it takes
# its per-(token, expert) naive path (no moe_align_block_size).
# gemma-4-26B-A4B: w13 N=1408 K=2816, w2 N=2816 K=704 (top_k 8), so a floor
# of 3 tokens is rows>=3 for w13 and rows>=24 for w2.
_MIN_ROWS: dict[tuple[int, int], int] = {
    (1408, 2816): 3,
    (2816, 704): 17,
}


def strix_moe_ok(rows: int, n: int, k: int) -> bool:
    """Whether the strix expert GEMM beats Triton at this (rows, n, k)."""
    return rows >= _MIN_ROWS.get((n, k), 0)


def _pad_rows(layer: torch.nn.Module, name: str) -> None:
    old = getattr(layer, name)
    *lead, k = old.shape
    store = torch.empty(*lead, k + ROW_PAD, dtype=old.dtype, device=old.device)
    store[..., :k].copy_(old)
    new = torch.nn.Parameter(store[..., :k], requires_grad=False)
    for attr, value in vars(old).items():
        setattr(new, attr, value)
    layer.register_parameter(name, new)
    # The freed packed tensor stays in the caching allocator, and the next
    # layer's (larger) padded tensor cannot reuse it: without this the cache
    # grows by one layer's experts per layer (13+ GB of host RAM on 35B).
    del old
    torch.cuda.empty_cache()


def _make_experts_cls():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    # Gated activations the fused epilogue can apply to the w13 gate half.
    # gemma-4's MoE is built with activation="gelu_tanh"
    # (hidden_activation gelu_pytorch_tanh); both are the same [gate; up] row
    # layout and the same n / 2 output, so only the epilogue differs.
    _FUSED = (MoEActivation.SILU, MoEActivation.GELU_TANH)

    class StrixTritonExperts(TritonExperts):
        def _strix_ok(self, hidden_states, w1, w2, activation, expert_map) -> bool:
            qc = self.quant_config
            return (
                hidden_states.dim() == 2
                and hidden_states.dtype == torch.bfloat16
                and w1.dtype == torch.bfloat16
                and w2.dtype == torch.bfloat16
                and not (
                    qc.use_fp8_w8a8
                    or qc.use_int8_w8a8
                    or qc.use_int8_w8a16
                    or qc.use_int4_w4a16
                )
                and self.w1_bias is None
                and self.w2_bias is None
                and self._lora_context is None
                and not self.expects_unquantized_inputs
                and expert_map is None
                and activation in _FUSED
                and self.activation_config.clamp_limit is None
                and w1.size(2) % 32 == 0
                and w2.size(2) % 32 == 0
                and w1.size(1) % 128 == 0
                and w2.size(1) % 128 == 0
                and w1.size(2) % 64 == 0
                and w2.size(2) % 64 == 0
            )

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            parent = super()
            if not self._strix_ok(hidden_states, w1, w2, activation, expert_map):
                return parent.apply(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )
            # A performance gate, not a capability one: shapes the tile table
            # was not tuned for go back to Triton in the range where it wins.
            num_tokens = hidden_states.size(0)
            if not (
                strix_moe_ok(num_tokens, w1.size(1), w1.size(2))
                and strix_moe_ok(num_tokens * topk_ids.size(1), w2.size(1), w2.size(2))
            ):
                return parent.apply(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )
            num_experts, num_tokens, n, k, top_k = self.moe_problem_size(
                hidden_states, w1, w2, topk_ids
            )
            bm, bn = bf16_blocks(num_tokens, top_k, num_experts)
            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_ids, bm, num_experts
            )
            slots = num_tokens * top_k
            # w13 with the activation-and-mul fused into its epilogue:
            # [slots, n / 2]. Both fused activations halve N, so the cache
            # extent is vLLM's own (adjust_N_for_activation) for either.
            cache2 = _resize_cache(
                workspace13, (slots, self.adjust_N_for_activation(n, activation))
            )
            torch.ops.strix.moe_gemm_bf16(
                cache2,
                hidden_states,
                w1,
                sorted_ids,
                expert_ids,
                num_post,
                None,
                top_k,
                bm,
                bn,
                True,
                activation.value,
            )
            cache3 = _resize_cache(workspace2, (slots, k))
            weights = (
                None
                if apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32)
            )
            torch.ops.strix.moe_gemm_bf16(
                cache3,
                cache2,
                w2,
                sorted_ids,
                expert_ids,
                num_post,
                weights,
                1,
                bm,
                bn,
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
            )

    return StrixTritonExperts


def _make_wna16_experts_cls():
    """The int4 (compressed-tensors WNA16) expert path, for gemma-4-26B AWQ.

    Neither the quantized MoE method nor the experts class is a CustomOp, so
    register_oot cannot hook them; `oracle/int_wna16.py` resolves the module
    global `TritonWNA16Experts` in both its backend table and the
    `allowed_experts` assert, so register() rebinds that global.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonWNA16Experts,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    _FUSED = (MoEActivation.SILU, MoEActivation.GELU_TANH)

    class StrixTritonWNA16Experts(TritonWNA16Experts):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Built while vLLM's config names the model; see ARCH_GATED.
            self._strix_w4a8 = model_gate("moe_w4a8")
            self._strix_w4_decode = model_gate("moe_w4a16_decode")

        def _strix_ok(
            self, hidden_states, w1, w2, activation, expert_map, a1q_scale, a2_scale
        ):
            qc = self.quant_config
            # Not quant_config.group_size: the experts see a FusedMoEQuantConfig,
            # whose WNA16 group is encoded as block_shape = [0, group].
            bs = self.block_shape
            group = None if not bs or len(bs) < 2 else bs[1]
            s1, s2 = self.w1_scale, self.w2_scale
            checks = {
                "2d": hidden_states.dim() == 2,
                "act_dtype": hidden_states.dtype == torch.bfloat16,
                "w1_uint8": w1.dtype == torch.uint8,
                "w2_uint8": w2.dtype == torch.uint8,
                "int4": qc.use_int4_w4a16,
                "act_scales": a1q_scale is None and a2_scale is None,
                "zero_point": self.w1_zp is None and self.w2_zp is None,
                "group": group in (32, 64, 128),
                "scales": (
                    s1 is not None
                    and s2 is not None
                    and s1.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and s2.dtype in (torch.bfloat16, torch.float16, torch.float32)
                ),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation in _FUSED,
                "w13_row": w1.size(2) % 8 == 0,
                "w2_row": w2.size(2) % 8 == 0,
            }
            bad = [name for name, ok in checks.items() if not ok]
            if bad:
                # Once per process: a silent fallback is how the first version
                # of this hook (bf16-scale-only) ran Triton on an fp16-scale
                # checkpoint without anyone noticing.
                from vllm.logger import init_logger

                init_logger("vllm.strix").warning_once(
                    "moe_w4a16 falls back to Triton: "
                    + ", ".join(bad)
                    + f" (group={group}, w1={w1.dtype}, "
                    + f"scales={None if s1 is None else s1.dtype}/"
                    + f"{None if s2 is None else s2.dtype})"
                )
            return not bad

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            parent = super()
            if not self._strix_ok(
                hidden_states, w1, w2, activation, expert_map, a1q_scale, a2_scale
            ):
                return parent.apply(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )
            num_tokens = hidden_states.size(0)
            top_k = topk_ids.size(1)
            # Logical (n, k) is what strix_moe_ok is keyed on; the weights hold
            # K/2 bytes per row. Same floor as the bf16 path.
            if not (
                strix_moe_ok(num_tokens, w1.size(1), w1.size(2) * 2)
                and strix_moe_ok(num_tokens * top_k, w2.size(1), w2.size(2) * 2)
            ):
                return parent.apply(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )
            num_experts = w1.size(0)
            n, k = w1.size(1), w2.size(1)
            group = int(self.block_shape[1])
            if self._strix_w4_decode and _w4_decode_ok(
                num_tokens, group, activation.value, hidden_states, w1, w2,
                self.w1_scale, self.w2_scale,
            ):
                return _run_decode(
                    self,
                    output,
                    hidden_states,
                    w1,
                    w2,
                    self.w1_scale,
                    self.w2_scale,
                    topk_weights,
                    topk_ids,
                    activation,
                    workspace13,
                    workspace2,
                    apply_router_weight_on_input,
                    "w4",
                )
            if self._strix_w4a8 and _w4a8_ok(num_tokens, group, n, k):
                return self._apply_w4a8(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    expert_map,
                    workspace13,
                    workspace2,
                    apply_router_weight_on_input,
                )
            bm, bn = wna16_blocks(num_tokens, n, w1.size(2) * 2)
            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_ids, bm, num_experts
            )
            slots = num_tokens * top_k
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            torch.ops.strix.moe_gemm_w4a16(
                cache2,
                hidden_states,
                w1,
                self.w1_scale,
                sorted_ids,
                expert_ids,
                num_post,
                None,
                top_k,
                bm,
                bn,
                True,
                activation.value,
                group,
            )
            cache3 = _resize_cache(workspace2, (slots, k))
            weights = (
                None
                if apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32)
            )
            torch.ops.strix.moe_gemm_w4a16(
                cache3,
                cache2,
                w2,
                self.w2_scale,
                sorted_ids,
                expert_ids,
                num_post,
                weights,
                1,
                bm,
                bn,
                False,
                "silu",
                group,
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
            )

        def _apply_w4a8(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            expert_map,
            workspace13,
            workspace2,
            apply_router_weight_on_input,
        ):
            """Prefill: int8 activations (per row and 128-element group) on the
            iu8 WMMA, see csrc/moe/moe_gemm_w4a8.hip."""
            num_tokens, top_k = hidden_states.size(0), topk_ids.size(1)
            n, k = w1.size(1), w2.size(1)
            bm, bn = w4a8_blocks()
            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_ids, bm, w1.size(0)
            )
            slots = num_tokens * top_k
            qa, sa = _act_quant_i8(hidden_states)
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            torch.ops.strix.moe_gemm_w4a8(
                cache2,
                qa,
                sa,
                w1,
                self.w1_scale,
                sorted_ids,
                expert_ids,
                num_post,
                None,
                top_k,
                bm,
                bn,
                True,
                activation.value,
            )
            qa, sa = _act_quant_i8(cache2)
            cache3 = _resize_cache(workspace2, (slots, k))
            weights = (
                None
                if apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32)
            )
            torch.ops.strix.moe_gemm_w4a8(
                cache3,
                qa,
                sa,
                w2,
                self.w2_scale,
                sorted_ids,
                expert_ids,
                num_post,
                weights,
                1,
                bm,
                bn,
                False,
                "silu",
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
            )

    return StrixTritonWNA16Experts


# moe_gemm_w4a8 (int8 activations): 1.34x (w13) / 1.19x (w2) over
# moe_gemm_w4a16 at 16k tokens of Qwen3.8-Flash-Next, quantization included.
# Teacher-forced top-1 vs the w4a16 path 1820/1820, mean |dlogprob| 0.038
# (switching w4a16's own weight staging moves it 0.036). Measured there only,
# so it is on for that architecture alone (strix_vllm.ARCH_GATED);
# STRIX_ENABLE=moe_w4a8 tries it elsewhere, STRIX_DISABLE=moe_w4a8 turns it off.
# STRIX_MOE_W4A8_MIN_TOKENS lowers the floor for accuracy runs on short prompts.
_W4A8_MIN_TOKENS = int(os.environ.get("STRIX_MOE_W4A8_MIN_TOKENS", "1024"))


def _w4a8_ok(num_tokens: int, group: int, n: int, k: int) -> bool:
    return (
        not disabled("moe_w4a8")
        and num_tokens >= _W4A8_MIN_TOKENS
        and group == 128
        and n % 128 == 0
        and k % 128 == 0
    )


# moe_gemm_w4a8's tile. 64x256 (see moe_gemm_w4a8.hip);
# STRIX_MOE_W4A8_BLOCK=64x128 or 128x128 for tile sweeps, read per call.
_W4A8_TILES = ((64, 256), (64, 128), (128, 128))


def w4a8_blocks() -> tuple[int, int]:
    spec = os.environ.get("STRIX_MOE_W4A8_BLOCK", "")
    if spec:
        bm, bn = (int(v) for v in spec.lower().split("x"))
        if (bm, bn) in _W4A8_TILES:
            return bm, bn
    return 64, 256


# moe_w4a16_decode (moe_decode mode "w4") takes batches of up to this many
# tokens (kernel limit 16) at the Qwen3.8-Flash-Next shapes (w13 K = 2560,
# w2 K = 640, group 128); larger ones keep moe_gemm_w4a16's 16x64 tile. The
# route is architecture-gated (Flash-Next on, other models through
# STRIX_ENABLE=moe_w4a16_decode). Its streaming kernel against moe_gemm_w4a16
# on the Flash-Next expert block (bench/kernels/moe_decode.py --model
# flash-next-w4, floor 104.3 us at 1 token): 131.5 vs 160.8 us at 1 token,
# 256.4 vs 285.7 at 2, 462.1 vs 516.0 at 4, 865.7 vs 952.5 at 8, 1562.1 vs
# 1688.8 at 16. STRIX_MOE_W4_DECODE_MAX_TOKENS=N sets the cap (0 = off, as
# STRIX_DISABLE=moe_w4a16_decode). (Compose passes it empty when unset.)
_W4_DECODE_MAX_TOKENS = min(
    16, int(os.environ.get("STRIX_MOE_W4_DECODE_MAX_TOKENS") or 16)
)


@functools.cache
def _w4_decode_geometry(
    silu_mul: bool, group: int, activation: str, tokens: int, n: int, k: int
) -> bool:
    """Whether a moe_w4a16_decode row of the kernel table takes this GEMM."""
    import strix

    return (
        strix.select(
            "moe_w4a16_decode",
            silu_mul=silu_mul,
            dtype="bf16",
            weight_dtype="uint8",
            weight_bits=4,
            quant="wna16",
            group_size=group,
            activation=activation,
            tokens=tokens,
            k=k,
            n=n,
        )
        is not None
    )


def _w4_decode_ok(
    tokens: int,
    group: int,
    activation: str,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
) -> bool:
    """moe_decode "w4" for both GEMMs: size cap, kernel table, layout (the
    streaming kernel reads contiguous weight and 16-bit scale rows)."""
    if disabled("moe_w4a16_decode") or not 0 < tokens <= _W4_DECODE_MAX_TOKENS:
        return False
    if not hasattr(torch.ops.strix, "moe_decode"):
        return False
    n1, k1 = w1.size(1), w1.size(2) * 2
    n2, k2 = w2.size(1), w2.size(2) * 2
    scales_ok = all(
        s.dim() == 3
        and s.dtype in (torch.bfloat16, torch.float16)
        and s.stride(2) == 1
        and s.stride(1) == s.size(2)
        and s.stride(0) % 2 == 0
        and s.data_ptr() % 4 == 0
        for s in (s1, s2)
    )
    rows_ok = w1.stride(1) == w1.size(2) and w2.stride(1) == w2.size(2)
    return (
        scales_ok
        and rows_ok
        and _w4_decode_geometry(True, group, activation, tokens, n1, k1)
        and _w4_decode_geometry(False, group, activation, tokens, n2, k2)
        and _decode_aligned(x, w1, w2)
    )


def _act_quant_i8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    sa = torch.empty(
        (x.size(0), x.size(1) // 128), dtype=torch.float32, device=x.device
    )
    torch.ops.strix.moe_act_quant_i8(x, q, sa)
    return q, sa


# moe_w8a8_decode takes batches of up to this many tokens (the kernel's limit
# is 16). STRIX_MOE_W8A8_DECODE_MAX_TOKENS lowers it to find the crossover with
# Triton; 0 leaves every batch on Triton.
_W8A8_DECODE_MAX_TOKENS = min(
    16, int(os.environ.get("STRIX_MOE_W8A8_DECODE_MAX_TOKENS", "16"))
)


# W8A8 prefill: batches of at least this many tokens leave vLLM's Triton W8A8
# fused_moe (8.8 ms per layer at a 2k chunk on Qwen3.6-35B-A3B-INT8-W8A8
# against a 5.7 ms hipBLASLt floor, ~20 % of prefill) for
# moe_act_quant_tok_i8 + moe_gemm_w8a8: the checkpoint's own arithmetic
# (per-token int8 activations, vLLM's quantization rule bit for bit, exact
# int32 sums on the iu8 WMMA, Triton's roundings around silu_and_mul), no
# per-weight ALU in the K loop. 2k / 8k prefill 0.487 / 2.16 s against 0.521
# / 2.16 s for a W8A16 GEMM (bf16 activations, bf16(q * s) weights) and
# 0.630 / 2.41 s on Triton. 0 turns the route off
# (as STRIX_DISABLE=moe_w8a8_prefill does).
_W8A8_PREFILL_MIN_TOKENS = int(os.environ.get("STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", "1024"))
# moe_gemm_w8a8's tiles.
_W8A8_TILES = ((64, 64), (64, 128), (128, 128))


@functools.cache
def _w8a8_decode_geometry(
    silu_mul: bool, act_dtype: str, tokens: int, n: int, k: int
) -> bool:
    """Whether a moe_w8a8_decode row of the kernel table takes this GEMM."""
    import strix

    return (
        strix.select(
            "moe_w8a8_decode",
            silu_mul=silu_mul,
            dtype="bf16",
            activation_dtype=act_dtype,
            weight_dtype="int8",
            weight_bits=8,
            quant="int8",
            group_size=0,
            activation="silu",
            tokens=tokens,
            k=k,
            n=n,
        )
        is not None
    )


def _aligned16(t: torch.Tensor) -> bool:
    return t.data_ptr() % 16 == 0


# moe_fp8_decode (moe_decode mode "fp8_raw") takes batches of up to this many
# tokens (the kernel's limit is 16) of FP8 experts whose two GEMMs both run
# raw; 0 leaves every batch on the GEMM path. Whole expert block, cold
# weights, us (bench/kernels/moe_decode.py, profiles/arch-runs/fixes7/b-moe.log),
# decode / strix GEMM: Qwen3.6-35B FP8 1: 145.5 / 149.9, 8: 849.1 / 904.1,
# 16: 1828 / 1574. The same kernel on bf16 experts and in bf16-staged FP8
# arithmetic was slower than the GEMM paths at every size (gemma-4-26B bf16
# 1 token 489.9 against Triton's 468.4; Flint FP8 123.6 vs 115.3; gemma-4-26B
# FP8 440.1 vs 259.6), so those keep the GEMMs.
_FP8_DECODE_MAX_TOKENS = min(
    16, int(os.environ.get("STRIX_MOE_FP8_DECODE_MAX_TOKENS", "8"))
)


@functools.cache
def _decode_geometry(
    silu_mul: bool, group: int, activation: str, tokens: int, n: int, k: int
) -> bool:
    """Whether a moe_fp8_decode row of the kernel table takes this GEMM."""
    import strix

    return (
        strix.select(
            "moe_fp8_decode",
            silu_mul=silu_mul,
            dtype="bf16",
            weight_dtype="fp8_e4m3",
            weight_bits=8,
            quant="fp8",
            group_size=group,
            activation=activation,
            tokens=tokens,
            k=k,
            n=n,
        )
        is not None
    )


def _decode_aligned(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> bool:
    """moe_decode's layout needs: unit K stride, 16-byte aligned weight rows
    and activation rows."""
    ok = x.dim() == 2 and x.stride(1) == 1 and x.stride(0) % 8 == 0 and _aligned16(x)
    for w in (w1, w2):
        size = w.element_size()
        ok = ok and (
            w.dim() == 3
            and w.stride(2) == 1
            and (w.stride(1) * size) % 16 == 0
            and (w.stride(0) * size) % 16 == 0
            and _aligned16(w)
        )
    return ok


def _run_decode(
    experts,
    output,
    x,
    w1,
    w2,
    s1,
    s2,
    topk_weights,
    topk_ids,
    activation,
    workspace13,
    workspace2,
    apply_router_weight_on_input,
    mode: str,
):
    """Both expert GEMMs on moe_decode (<= 16 tokens, mode "fp8_raw" or
    "w4"), routed from topk_ids (no moe_align_block_size), then vLLM's
    moe_sum. Any routing is taken: ids outside [0, E) - vLLM's -1 for
    CUDA-graph and DP padding tokens - get zero rows, as in Triton. fp8_raw
    passes the fused activation to w2 as fp16, as moe_gemm_fp8_raw does."""
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    tokens, top_k = topk_ids.shape
    n, k = w1.size(1), w2.size(1)
    slots = tokens * top_k
    ids = topk_ids
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    cache2 = _resize_cache(workspace13, (slots, n // 2))
    if mode == "fp8_raw":
        cache2 = cache2.view(torch.float16)
    torch.ops.strix.moe_decode(
        cache2, x, w1, s1, ids, None, top_k, mode, activation.value
    )
    cache3 = _resize_cache(workspace2, (slots, k))
    weights = (
        None
        if apply_router_weight_on_input
        else topk_weights.reshape(-1).to(torch.float32).contiguous()
    )
    torch.ops.strix.moe_decode(cache3, cache2, w2, s2, ids, weights, 1, mode, "none")
    experts.moe_sum(cache3.view(tokens, top_k, k), output, topk_ids, None)


def _make_int8_experts_cls(decode: bool = True, prefill: bool = False):
    """The int8 expert path, for Qwen3.6-35B-A3B-INT8-W8A8.

    compressed-tensors int8 MoE keeps signed int8 [E, N, K] weights and one
    scale per output channel; activations are quantized per token by the
    reference. `decode`: batches of <= 16 tokens run moe_w8a8_decode, the same
    W8A8 arithmetic as the reference. `prefill`: batches of at least
    _W8A8_PREFILL_MIN_TOKENS run moe_gemm_w8a8 (W8A8 as the reference, iu8
    WMMA). Batches neither takes stay on vLLM's TritonExperts. `oracle/int8.py`
    imports TritonExperts *inside* its selector, so register() rebinds
    `backend_to_kernel_cls` rather than a class global.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    class StrixInt8Experts(TritonExperts):
        _decode = decode
        _prefill = prefill

        @property
        def expects_unquantized_inputs(self) -> bool:
            # With the decode or prefill path, the prepare step leaves the
            # input bf16: moe_w8a8_decode quantizes it per token as it stages
            # the rows (vLLM's per_token_quant_int8 rule, one launch fewer per
            # layer), the prefill route keeps it bf16, and the TritonExperts
            # fallback quantizes it itself in apply().
            return self._decode or self._prefill or super().expects_unquantized_inputs

        def _decode_ok(
            self,
            hidden_states,
            w1,
            w2,
            topk_ids,
            activation,
            expert_map,
            a1q_scale,
            a2_scale,
        ) -> bool:
            tokens = hidden_states.size(0)
            if not 0 < tokens <= _W8A8_DECODE_MAX_TOKENS or hidden_states.dim() != 2:
                return False  # a size gate, not a capability one: no warning
            s1, s2 = self.w1_scale, self.w2_scale
            i8 = hidden_states.dtype == torch.int8
            act_dtype = "int8" if i8 else "bf16"
            geometry = (
                w1.dim() == 3
                and w2.dim() == 3
                and w1.size(1) % 128 == 0
                and w2.size(1) % 128 == 0
                and _w8a8_decode_geometry(
                    True, act_dtype, tokens, w1.size(1), w1.size(2)
                )
                and _w8a8_decode_geometry(
                    False, "bf16", tokens, w2.size(1), w2.size(2)
                )
            )
            checks = {
                # vLLM's prepare step quantizes the input per token (int8 rows
                # + [T, 1] fp32 scales); a bf16 input is quantized the same way
                # inside the kernel.
                "act": (
                    i8
                    and a1q_scale is not None
                    and a1q_scale.dtype == torch.float32
                    and a1q_scale.numel() == tokens
                    and a2_scale is None
                )
                or (
                    hidden_states.dtype == torch.bfloat16
                    and a1q_scale is None
                    and a2_scale is None
                ),
                "int8_w8a8": self.quant_config.use_int8_w8a8,
                # The kernel quantizes the w2 input per row; a per-tensor
                # activation scheme would need the reference's tensor scale.
                "per_token": self.per_act_token_quant and self.block_shape is None,
                "w_int8": w1.dtype == torch.int8 and w2.dtype == torch.int8,
                "scales": (
                    s1 is not None
                    and s2 is not None
                    and s1.dtype == torch.float32
                    and s2.dtype == torch.float32
                    and s1.is_contiguous()
                    and s2.is_contiguous()
                    and s1.numel() == w1.size(0) * w1.size(1)
                    and s2.numel() == w2.size(0) * w2.size(1)
                ),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation == MoEActivation.SILU
                and self.activation_config.clamp_limit is None,
                "geometry": geometry,
                "aligned": (
                    w1.stride(2) == 1
                    and w2.stride(2) == 1
                    and w1.stride(1) % 16 == 0
                    and w2.stride(1) % 16 == 0
                    and w1.stride(0) % 16 == 0
                    and w2.stride(0) % 16 == 0
                    and _aligned16(w1)
                    and _aligned16(w2)
                    and hidden_states.stride(1) == 1
                    and hidden_states.stride(0) % 16 == 0
                    and _aligned16(hidden_states)
                ),
                "topk_ids": topk_ids.dim() == 2,
            }
            bad = [name for name, ok in checks.items() if not ok]
            if bad:
                from vllm.logger import init_logger

                init_logger("vllm.strix").warning_once(
                    "moe_w8a8_decode falls back to Triton: "
                    + ", ".join(bad)
                    + f" | act {hidden_states.dtype} w1 {tuple(w1.shape)} "
                    + f"w2 {tuple(w2.shape)} block {self.block_shape}"
                )
            return not bad

        def _apply_decode(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            a1q_scale,
            workspace13,
            workspace2,
            apply_router_weight_on_input,
        ):
            """<= 16 tokens: both expert GEMMs on moe_w8a8_decode, routed from
            topk_ids (no moe_align_block_size), then vLLM's moe_sum. Any routing
            is taken: ids outside [0, E) - vLLM gives CUDA-graph and DP padding
            tokens -1 (VLLM_MOE_SKIP_PADDING) - get zero rows, as in Triton."""
            tokens, top_k = topk_ids.shape
            e, n, k = w1.size(0), w1.size(1), w2.size(1)
            slots = tokens * top_k
            ids = topk_ids
            if ids.dtype != torch.int32 or not ids.is_contiguous():
                ids = ids.to(torch.int32).contiguous()
            x_scale = None
            if hidden_states.dtype == torch.int8:
                x_scale = a1q_scale.reshape(-1).contiguous()
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            torch.ops.strix.moe_w8a8_decode(
                cache2,
                hidden_states,
                x_scale,
                w1,
                self.w1_scale.reshape(e, n),
                ids,
                None,
                top_k,
                True,
            )
            cache3 = _resize_cache(workspace2, (slots, k))
            weights = (
                None
                if apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32).contiguous()
            )
            torch.ops.strix.moe_w8a8_decode(
                cache3,
                cache2,
                None,
                w2,
                self.w2_scale.reshape(e, k),
                ids,
                weights,
                1,
                False,
            )
            self.moe_sum(cache3.view(tokens, top_k, k), output, topk_ids, None)

        def _w8a8_prefill_ok(
            self, hidden_states, w1, w2, topk_ids, activation, expert_map, a1q_scale, a2_scale
        ) -> bool:
            """moe_gemm_w8a8 for this prefill batch (the size gate passed)."""
            tokens = hidden_states.size(0)
            s1, s2 = self.w1_scale, self.w2_scale
            bm, bn = rows_blocks(tokens, topk_ids.size(1), w1.size(0))
            if (bm, bn) not in _W8A8_TILES:
                bm, bn = 64, 128
            checks = {
                "act": (
                    hidden_states.dtype == torch.int8
                    and a1q_scale is not None
                    and a1q_scale.dtype == torch.float32
                    and a1q_scale.numel() == tokens
                    and a2_scale is None
                    and hidden_states.stride(0) % 16 == 0
                )
                or (
                    hidden_states.dtype == torch.bfloat16
                    and a1q_scale is None
                    and a2_scale is None
                    and hidden_states.stride(0) % 8 == 0
                ),
                "2d": hidden_states.dim() == 2 and hidden_states.stride(1) == 1,
                "int8_w8a8": self.quant_config.use_int8_w8a8,
                "per_token": self.per_act_token_quant and self.block_shape is None,
                "w_int8": w1.dtype == torch.int8 and w2.dtype == torch.int8,
                "scales": (
                    s1 is not None
                    and s2 is not None
                    and s1.dtype == torch.float32
                    and s2.dtype == torch.float32
                    and s1.is_contiguous()
                    and s2.is_contiguous()
                    and s1.numel() == w1.size(0) * w1.size(1)
                    and s2.numel() == w2.size(0) * w2.size(1)
                ),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation == MoEActivation.SILU
                and self.activation_config.clamp_limit is None,
                "geometry": (
                    w1.dim() == 3
                    and w2.dim() == 3
                    and w1.size(2) % 64 == 0
                    and w2.size(2) % 64 == 0
                    and w1.size(1) % bn == 0
                    and w2.size(1) % bn == 0
                ),
                "aligned": (
                    w1.stride(2) == 1
                    and w2.stride(2) == 1
                    and w1.stride(1) % 16 == 0
                    and w2.stride(1) % 16 == 0
                    and w1.stride(0) % 16 == 0
                    and w2.stride(0) % 16 == 0
                    and _aligned16(w1)
                    and _aligned16(w2)
                    and _aligned16(hidden_states)
                ),
                "topk_ids": topk_ids.dim() == 2,
            }
            bad = [name for name, ok in checks.items() if not ok]
            if bad:
                from vllm.logger import init_logger

                init_logger("vllm.strix").warning_once(
                    "moe_gemm_w8a8 falls back: "
                    + ", ".join(bad)
                    + f" | act {hidden_states.dtype} w1 {tuple(w1.shape)} "
                    + f"w2 {tuple(w2.shape)} block {self.block_shape}"
                )
            return not bad

        def _apply_w8a8_prefill(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            a1q_scale,
            workspace13,
            workspace2,
            apply_router_weight_on_input,
        ):
            """Prefill: per-token int8 activations (vLLM's rule), both expert
            GEMMs on moe_gemm_w8a8 over moe_align_block_size, then moe_sum."""
            tokens, top_k = topk_ids.shape
            e, n, k = w1.size(0), w1.size(1), w2.size(1)
            bm, bn = rows_blocks(tokens, top_k, e)
            if (bm, bn) not in _W8A8_TILES:
                bm, bn = 64, 128
            sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, bm, e)
            dev = hidden_states.device
            if hidden_states.dtype == torch.int8:
                qa, sa = hidden_states, a1q_scale.reshape(-1).contiguous()
            else:
                qa = torch.empty(hidden_states.shape, dtype=torch.int8, device=dev)
                sa = torch.empty(tokens, dtype=torch.float32, device=dev)
                torch.ops.strix.moe_act_quant_tok_i8(hidden_states, qa, sa)
            slots = tokens * top_k
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            torch.ops.strix.moe_gemm_w8a8(
                cache2,
                qa,
                sa,
                w1,
                self.w1_scale.reshape(e, n),
                sorted_ids,
                expert_ids,
                num_post,
                None,
                top_k,
                bm,
                bn,
                True,
            )
            # The w2 input, quantized per row as vLLM quantizes its
            # silu_and_mul output for the second Triton GEMM.
            q2 = torch.empty((slots, n // 2), dtype=torch.int8, device=dev)
            s2 = torch.empty(slots, dtype=torch.float32, device=dev)
            torch.ops.strix.moe_act_quant_tok_i8(cache2, q2, s2)
            cache3 = _resize_cache(workspace2, (slots, k))
            weights = (
                None
                if apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32).contiguous()
            )
            torch.ops.strix.moe_gemm_w8a8(
                cache3,
                q2,
                s2,
                w2,
                self.w2_scale.reshape(e, k),
                sorted_ids,
                expert_ids,
                num_post,
                weights,
                1,
                bm,
                bn,
                False,
            )
            self.moe_sum(cache3.view(tokens, top_k, k), output, topk_ids, None)

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            parent = super()
            fallback = {
                "output": output,
                "hidden_states": hidden_states,
                "w1": w1,
                "w2": w2,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
                "activation": activation,
                "global_num_experts": global_num_experts,
                "expert_map": expert_map,
                "a1q_scale": a1q_scale,
                "a2_scale": a2_scale,
                "workspace13": workspace13,
                "workspace2": workspace2,
                "expert_tokens_meta": expert_tokens_meta,
                "apply_router_weight_on_input": apply_router_weight_on_input,
            }
            if self._decode and self._decode_ok(
                hidden_states,
                w1,
                w2,
                topk_ids,
                activation,
                expert_map,
                a1q_scale,
                a2_scale,
            ):
                return self._apply_decode(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    a1q_scale,
                    workspace13,
                    workspace2,
                    apply_router_weight_on_input,
                )
            num_tokens = hidden_states.size(0)
            # The prefill route: a size gate, checked before the capability
            # checks so that mid-size batches fall back without a warning.
            if (
                self._prefill
                and num_tokens >= _W8A8_PREFILL_MIN_TOKENS
                and self._w8a8_prefill_ok(
                    hidden_states,
                    w1,
                    w2,
                    topk_ids,
                    activation,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                )
            ):
                return self._apply_w8a8_prefill(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    a1q_scale,
                    workspace13,
                    workspace2,
                    apply_router_weight_on_input,
                )
            return parent.apply(**fallback)

    return StrixInt8Experts


def _make_fp8_experts_cls(raw: bool = True, decode: bool = True):
    """The FP8 expert path: Qwen3.6-35B-A3B-FP8 and the other block-scaled or
    per-channel float8_e4m3fn MoE checkpoints.

    vLLM's Triton FP8 MoE quantizes the activations to FP8 and runs an untuned
    block-scaled Triton GEMM. Strix keeps the activations in bf16 (the class
    asks the prepare step to defer input quantization, so `hidden_states`
    arrives bf16) and decodes the FP8 expert weights into LDS in front of a
    bf16 WMMA loop. As with the int8 path, `oracle/fp8.py` imports
    TritonExperts inside its selector, so register() rebinds
    `backend_to_kernel_cls`.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    _FUSED = (MoEActivation.SILU, MoEActivation.GELU_TANH)

    class StrixFp8Experts(TritonExperts):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Decided while the model is built, when its architecture is known.
            self._raw = raw and fp16_activations_ok("moe_fp8_raw")
            # Raw w13 with a bf16 intermediate, bf16-activation w2 (see
            # FP16_INTER_UNSAFE).
            self._raw_w2 = self._raw and not fp16_intermediate_unsafe()
            self._decode = decode and _FP8_DECODE_MAX_TOKENS > 0

        def _decode_ok(self, hidden_states, w1, w2, topk_ids, activation) -> bool:
            """moe_fp8_decode for this batch: a size gate (no warning), then
            the kernel table's geometry and the layout (_strix_ok passed)."""
            tokens = hidden_states.size(0)
            if not 0 < tokens <= _FP8_DECODE_MAX_TOKENS or topk_ids.dim() != 2:
                return False
            if not (self._raw and self._raw_w2):
                return False  # a staged GEMM: slower than moe_gemm_fp8 (see above)
            group = 128 if self.block_shape is not None else 0
            act = activation.value
            return (
                _decode_geometry(True, group, act, tokens, w1.size(1), w1.size(2))
                and _decode_geometry(False, group, act, tokens, w2.size(1), w2.size(2))
                and _decode_aligned(hidden_states, w1, w2)
            )

        @property
        def expects_unquantized_inputs(self) -> bool:
            return True

        @staticmethod
        def prepare_fp8_weights(
            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
        ):
            # convert_to_fp8_moe_kernel_format calls this once, as the weights
            # are converted to the runtime format (forks without the hook:
            # register() wraps the function instead).
            return _pad_fp8_rows(w13), _pad_fp8_rows(w2), w13_scale, w2_scale

        def _scales(self, w, s, name):
            """fp32 block scales [E, N/128, K/128] or per-channel [E, N], or
            None when the layout is one the kernel does not take."""
            e, n, k = w.shape
            if self.block_shape is not None:
                if list(self.block_shape) != [128, 128] or n % 128 or k % 128:
                    return None
                if s.shape != (e, n // 128, k // 128):
                    return None
                return s.to(torch.float32).contiguous()
            if s.numel() != e * n:
                return None
            return s.reshape(e, n).contiguous()

        def _strix_ok(self, hidden_states, w1, w2, activation, expert_map, a1q_scale):
            checks = {
                "2d": hidden_states.dim() == 2,
                "act": hidden_states.dtype == torch.bfloat16 and a1q_scale is None,
                "w1_fp8": w1.dtype == torch.float8_e4m3fn,
                "w2_fp8": w2.dtype == torch.float8_e4m3fn,
                "fp8_w8a8": self.quant_config.use_fp8_w8a8,
                "scales": (
                    self.w1_scale is not None
                    and self.w2_scale is not None
                    and self._scales(w1, self.w1_scale, "w1") is not None
                    and self._scales(w2, self.w2_scale, "w2") is not None
                ),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation in _FUSED,
                # Block scales need whole 128-K blocks; per-channel only the
                # kernel's 64-K step (gemma-4's w2 has K = 704).
                "w13_row": w1.size(2) % (128 if self.block_shape else 64) == 0,
                "w2_row": w2.size(2) % (128 if self.block_shape else 64) == 0,
                "n128": w1.size(1) % 128 == 0 and w2.size(1) % 128 == 0,
                "aligned": w1.stride(1) % 16 == 0 and w2.stride(1) % 16 == 0,
            }
            bad = [name for name, ok in checks.items() if not ok]
            if bad:
                from vllm.logger import init_logger

                init_logger("vllm.strix").warning_once(
                    "moe_fp8 falls back to Triton: "
                    + ", ".join(bad)
                    + f" | act {hidden_states.dtype} block {self.block_shape}"
                    + f" w1 {tuple(w1.shape)} w2 {tuple(w2.shape)}"
                    + f" s1 {None if self.w1_scale is None else tuple(self.w1_scale.shape)}"
                    + f" s2 {None if self.w2_scale is None else tuple(self.w2_scale.shape)}"
                )
            return not bad

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            parent = super()
            fallback = {
                "output": output,
                "hidden_states": hidden_states,
                "w1": w1,
                "w2": w2,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
                "activation": activation,
                "global_num_experts": global_num_experts,
                "expert_map": expert_map,
                "a1q_scale": a1q_scale,
                "a2_scale": a2_scale,
                "workspace13": workspace13,
                "workspace2": workspace2,
                "expert_tokens_meta": expert_tokens_meta,
                "apply_router_weight_on_input": apply_router_weight_on_input,
            }
            if not self._strix_ok(
                hidden_states, w1, w2, activation, expert_map, a1q_scale
            ):
                return parent.apply(**fallback)
            if self._decode and self._decode_ok(
                hidden_states, w1, w2, topk_ids, activation
            ):
                # The raw GEMM path's arithmetic: fp16 activations, exact
                # weights, an fp16 intermediate between the two GEMMs.
                return _run_decode(
                    self,
                    output,
                    hidden_states,
                    w1,
                    w2,
                    self._scales(w1, self.w1_scale, "w1"),
                    self._scales(w2, self.w2_scale, "w2"),
                    topk_weights,
                    topk_ids,
                    activation,
                    workspace13,
                    workspace2,
                    apply_router_weight_on_input,
                    "fp8_raw",
                )
            num_tokens = hidden_states.size(0)
            top_k = topk_ids.size(1)
            # No strix_moe_ok floor here: _MIN_ROWS compares the bf16 kernels,
            # and vLLM's FP8 Triton MoE is the untuned W8A8 path (4.4 tok/s
            # decode on Qwen3.6-35B-A3B-FP8), never the faster one.
            num_experts = w1.size(0)
            n, k = w1.size(1), w2.size(1)
            s1 = self._scales(w1, self.w1_scale, "w1")
            s2 = self._scales(w2, self.w2_scale, "w2")
            raw = self._raw
            if raw:
                bm, bn = fp8_raw_blocks(num_tokens, w1.size(1), w1.size(2))
            else:
                bm, bn = fp8_blocks(num_tokens)
            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_ids, bm, num_experts
            )
            slots = num_tokens * top_k
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            gemm = torch.ops.strix.moe_gemm_fp8_raw if raw else torch.ops.strix.moe_gemm_fp8
            x = hidden_states
            if raw:
                # fp16 activations in. The fused activation is written as fp16
                # for a raw w2 to read as-is (same itemsize as the bf16 cache),
                # or kept bf16 when it can leave the fp16 range.
                x = hidden_states.to(torch.float16)
                if self._raw_w2:
                    cache2 = cache2.view(torch.float16)
            gemm(
                cache2,
                x,
                w1,
                s1,
                sorted_ids,
                expert_ids,
                num_post,
                None,
                top_k,
                bm,
                bn,
                True,
                activation.value,
            )
            cache3 = _resize_cache(workspace2, (slots, k))
            weights = (
                None
                if apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32)
            )
            gemm2 = (
                gemm if not raw or self._raw_w2 else torch.ops.strix.moe_gemm_fp8
            )
            gemm2(
                cache3,
                cache2,
                w2,
                s2,
                sorted_ids,
                expert_ids,
                num_post,
                weights,
                1,
                bm,
                bn,
                False,
                "silu",
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
            )

    return StrixFp8Experts


def register() -> None:
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    pad = not disabled("moe_pad")
    gemm = not disabled("moe_gemm")
    w4a16 = not disabled("moe_w4a16")
    if pad or gemm:
        experts_cls = _make_experts_cls() if gemm else None

        @UnquantizedFusedMoEMethod.register_oot
        class StrixUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
            def __init__(self, moe):
                super().__init__(moe)
                if experts_cls is not None and self.experts_cls is TritonExperts:
                    self.experts_cls = experts_cls

            def process_weights_after_loading(self, layer) -> None:
                if pad and not self.moe.moe_parallel_config.enable_eplb:
                    _pad_rows(layer, "w13_weight")
                    _pad_rows(layer, "w2_weight")
                super().process_weights_after_loading(layer)

    if w4a16:
        from vllm.model_executor.layers.fused_moe.oracle import int_wna16

        cls = _make_wna16_experts_cls()
        int_wna16.TritonWNA16Experts = cls
        # A future upstream change that imports the class inside the selector
        # instead of reading the module global would silently bypass this.
        assert int_wna16.TritonWNA16Experts is cls

    if not disabled("moe_fp8"):
        from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle

        fp8_cls = _make_fp8_experts_cls(
            raw=not disabled("moe_fp8_raw"), decode=not disabled("moe_fp8_decode")
        )
        fp8_orig = fp8_oracle.backend_to_kernel_cls

        def _fp8_backend_to_kernel_cls(backend, _orig=fp8_orig, _cls=fp8_cls):
            if backend == fp8_oracle.Fp8MoeBackend.TRITON:
                return [_cls]
            return _orig(backend)

        # fp8.py imports TritonExperts inside the selector too, so the global to
        # rebind is the selector itself.
        fp8_oracle.backend_to_kernel_cls = _fp8_backend_to_kernel_cls
        assert fp8_oracle.backend_to_kernel_cls is _fp8_backend_to_kernel_cls

        # The expert rows are padded once, as the weights are converted to the
        # runtime format: by StrixFp8Experts.prepare_fp8_weights where
        # convert_to_fp8_moe_kernel_format takes the experts class (upstream
        # #70295). Older forks take `fp8_backend` first and have no hook, so
        # the function is wrapped there. Callers import it by name, so the
        # modules that already hold it are rebound too.
        import inspect
        import sys

        convert_orig = fp8_oracle.convert_to_fp8_moe_kernel_format
        params = inspect.signature(convert_orig).parameters
        if next(iter(params), None) == "fp8_backend":

            def _convert(*args, _orig=convert_orig, **kwargs):
                w13, w2, w13_scale, w2_scale = _orig(*args, **kwargs)
                backend = kwargs.get("fp8_backend", args[0] if args else None)
                if backend == fp8_oracle.Fp8MoeBackend.TRITON:
                    w13, w2 = _pad_fp8_rows(w13), _pad_fp8_rows(w2)
                return w13, w2, w13_scale, w2_scale

            # __dict__, not getattr: a module-level __getattr__
            # (torch.utils.mkldnn builds its ScriptModules there, warning on
            # Python 3.14) must not run.
            for mod in list(sys.modules.values()):
                namespace = getattr(mod, "__dict__", None) or {}
                if namespace.get("convert_to_fp8_moe_kernel_format") is convert_orig:
                    mod.convert_to_fp8_moe_kernel_format = _convert
        else:
            # The hook path: fail loudly if upstream stops consulting it.
            assert "prepare_fp8_weights" in inspect.getsource(convert_orig)

    # Decode-sized W8A8 experts (moe_w8a8_decode, <= 16 tokens) and prefill
    # batches (moe_gemm_w8a8 from _W8A8_PREFILL_MIN_TOKENS), on unless
    # disabled; other batches stay on Triton's int8 path.
    int8_decode = not disabled("moe_w8a8_decode") and _W8A8_DECODE_MAX_TOKENS > 0
    int8_prefill = not disabled("moe_w8a8_prefill") and _W8A8_PREFILL_MIN_TOKENS > 0
    if int8_decode or int8_prefill:
        from vllm.model_executor.layers.fused_moe.oracle import int8 as int8_oracle

        cls = _make_int8_experts_cls(decode=int8_decode, prefill=int8_prefill)
        orig = int8_oracle.backend_to_kernel_cls

        def _backend_to_kernel_cls(backend, _orig=orig, _cls=cls):
            from vllm.model_executor.layers.fused_moe.oracle.int8 import (
                Int8MoeBackend,
            )

            if backend == Int8MoeBackend.TRITON:
                return [_cls]
            return _orig(backend)

        # Unlike the WNA16 oracle, int8.py imports TritonExperts inside the
        # selector, so the global to rebind is the selector itself.
        int8_oracle.backend_to_kernel_cls = _backend_to_kernel_cls
        assert int8_oracle.backend_to_kernel_cls is _backend_to_kernel_cls

        # Pad the int8 expert rows once, as the weights are converted to the
        # backend's format (as for FP8 above; STRIX_DISABLE=moe_pad keeps the
        # packed rows). The compressed-tensors method imports the function by
        # name, so it is imported first and every module holding it rebound.
        if not disabled("moe_pad"):
            import importlib
            import sys

            try:
                importlib.import_module(
                    "vllm.model_executor.layers.quantization.compressed_tensors."
                    "compressed_tensors_moe.compressed_tensors_moe_w8a8_int8"
                )
            except ImportError:
                pass
            int8_convert_orig = int8_oracle.convert_to_int8_moe_kernel_format

            def _int8_convert(*args, _orig=int8_convert_orig, **kwargs):
                w13, w2 = _orig(*args, **kwargs)
                backend = kwargs.get("int8_backend", args[0] if args else None)
                if backend == int8_oracle.Int8MoeBackend.TRITON:
                    w13, w2 = _pad_int8_rows(w13), _pad_int8_rows(w2)
                return w13, w2

            for mod in list(sys.modules.values()):
                namespace = getattr(mod, "__dict__", None) or {}
                if namespace.get("convert_to_int8_moe_kernel_format") is int8_convert_orig:
                    mod.convert_to_int8_moe_kernel_format = _int8_convert
