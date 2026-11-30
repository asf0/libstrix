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

moe_w4a8 (prefill, architecture-gated): int8 activations per (row, 128-group)
on the iu8 WMMA (moe_gemm_w4a8).
"""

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


def _act_quant_i8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    sa = torch.empty(
        (x.size(0), x.size(1) // 128), dtype=torch.float32, device=x.device
    )
    torch.ops.strix.moe_act_quant_i8(x, q, sa)
    return q, sa


def _make_int8_experts_cls():
    """The int8 expert path, for Qwen3.6-35B-A3B-INT8-W8A8.

    compressed-tensors int8 MoE keeps signed int8 [E, N, K] weights and one
    scale per output channel; activations are quantized per token by the
    reference. Strix dequantizes the weights into LDS and runs bf16 WMMA with
    bf16 activations (W8A16), which is more accurate and streams half the
    bytes. `oracle/int8.py` imports TritonExperts *inside* its selector, so
    register() rebinds `backend_to_kernel_cls` rather than a class global.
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

    class StrixInt8Experts(TritonExperts):
        def _strix_ok(
            self, hidden_states, w1, w2, activation, expert_map, a1q_scale, a2_scale
        ):
            s1, s2 = self.w1_scale, self.w2_scale
            # vLLM's prepare step quantizes activations for this path, so they
            # arrive int8 with a per-token scale; a bf16 input is also accepted
            # (unquantized-inputs mode). apply() dequantizes in the int8 case.
            act_ok = (
                hidden_states.dtype == torch.int8
                and a1q_scale is not None
                and a2_scale is None
            ) or (
                hidden_states.dtype == torch.bfloat16
                and a1q_scale is None
                and a2_scale is None
            )
            checks = {
                "2d": hidden_states.dim() == 2,
                "act": act_ok,
                "w1_int8": w1.dtype == torch.int8,
                "w2_int8": w2.dtype == torch.int8,
                "int8_w8a8": self.quant_config.use_int8_w8a8,
                "scales": (
                    s1 is not None
                    and s2 is not None
                    and s1.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and s2.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and s1.numel() == w1.size(0) * w1.size(1)
                    and s2.numel() == w2.size(0) * w2.size(1)
                ),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation in _FUSED,
                "w13_row": w1.size(2) % 64 == 0,
                "w2_row": w2.size(2) % 64 == 0,
                "n128": w1.size(1) % 128 == 0 and w2.size(1) % 128 == 0,
            }
            bad = [name for name, ok in checks.items() if not ok]
            if bad:
                from vllm.logger import init_logger

                init_logger("vllm.strix").warning_once(
                    "moe_w8a16 falls back to Triton: "
                    + ", ".join(bad)
                    + f" | act {hidden_states.dtype} a1q {None if a1q_scale is None else tuple(a1q_scale.shape)}"
                    + f" w1 {tuple(w1.shape)} w2 {tuple(w2.shape)}"
                    + f" s1 {None if s1 is None else tuple(s1.shape)} {None if s1 is None else s1.dtype}"
                    + f" s2 {None if s2 is None else tuple(s2.shape)}"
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
                hidden_states, w1, w2, activation, expert_map, a1q_scale, a2_scale
            ):
                return parent.apply(**fallback)
            num_tokens = hidden_states.size(0)
            top_k = topk_ids.size(1)
            if not (
                strix_moe_ok(num_tokens, w1.size(1), w1.size(2))
                and strix_moe_ok(num_tokens * top_k, w2.size(1), w2.size(2))
            ):
                return parent.apply(**fallback)
            num_experts = w1.size(0)
            n, k = w1.size(1), w2.size(1)
            # int8 activations from the prepare step, with their own per-token
            # scale: dequantize exactly (fp32 product, then bf16) so the
            # activations match the reference's and only the weight accumu-
            # lation differs.
            x = hidden_states
            if x.dtype == torch.int8:
                x = (x * a1q_scale.reshape(-1, 1)).to(torch.bfloat16)
            s1 = self.w1_scale.reshape(num_experts, n).contiguous()
            s2 = self.w2_scale.reshape(num_experts, k).contiguous()
            bm, bn = strix_blocks(num_tokens)
            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_ids, bm, num_experts
            )
            slots = num_tokens * top_k
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            torch.ops.strix.moe_gemm_w8a16(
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
            torch.ops.strix.moe_gemm_w8a16(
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

    return StrixInt8Experts


def _make_fp8_experts_cls(raw: bool = True):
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

        @property
        def expects_unquantized_inputs(self) -> bool:
            return True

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

        fp8_cls = _make_fp8_experts_cls(raw=not disabled("moe_fp8_raw"))
        fp8_orig = fp8_oracle.backend_to_kernel_cls

        def _fp8_backend_to_kernel_cls(backend, _orig=fp8_orig, _cls=fp8_cls):
            if backend == fp8_oracle.Fp8MoeBackend.TRITON:
                return [_cls]
            return _orig(backend)

        # fp8.py imports TritonExperts inside the selector too, so the global to
        # rebind is the selector itself.
        fp8_oracle.backend_to_kernel_cls = _fp8_backend_to_kernel_cls
        assert fp8_oracle.backend_to_kernel_cls is _fp8_backend_to_kernel_cls

        # Pad the expert rows once, as the weights are converted to the
        # backend's runtime format. Callers import the function by name, so the
        # modules that already hold it are rebound too.
        import sys

        convert_orig = fp8_oracle.convert_to_fp8_moe_kernel_format

        def _convert(*args, _orig=convert_orig, **kwargs):
            w13, w2, w13_scale, w2_scale = _orig(*args, **kwargs)
            backend = kwargs.get("fp8_backend", args[0] if args else None)
            if backend == fp8_oracle.Fp8MoeBackend.TRITON:
                w13, w2 = _pad_fp8_rows(w13), _pad_fp8_rows(w2)
            return w13, w2, w13_scale, w2_scale

        # __dict__, not getattr: a module-level __getattr__ (torch.utils.mkldnn
        # builds its ScriptModules there, warning on Python 3.14) must not run.
        for mod in list(sys.modules.values()):
            namespace = getattr(mod, "__dict__", None) or {}
            if namespace.get("convert_to_fp8_moe_kernel_format") is convert_orig:
                mod.convert_to_fp8_moe_kernel_format = _convert

    # Opt-in: a bf16-WMMA W8A16 expert GEMM loses to Triton's int8 WMMA on
    # this checkpoint (prefill -3.7 %, decode x1 -32 %), so it is off unless
    # STRIX_MOE_W8A16 is set.
    if os.environ.get("STRIX_MOE_W8A16") and not disabled("moe_w8a16"):
        from vllm.model_executor.layers.fused_moe.oracle import int8 as int8_oracle

        cls = _make_int8_experts_cls()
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
