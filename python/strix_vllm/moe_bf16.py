# SPDX-License-Identifier: GPL-3.0-only
"""The bf16 expert path of `strix_vllm.moe`: `StrixTritonExperts` (both GEMMs on
`torch.ops.strix.moe_gemm_bf16`, gate nonlinearity fused into w13).

The routing and the kernel calls are C++ (csrc/dispatch/moe_bf16_wna16.cpp):
`torch.ops.strix.moe_bf16_plan` checks the tensors, applies the measured
floor and picks the tile (through the shared policy ops, which a hot-A/B
candidate overrides at the dispatcher), and `moe_bf16_run` makes both GEMM
calls. This class keeps the gates on vLLM attributes, the fallback to vLLM's
TritonExperts, and vLLM's moe_align_block_size, workspaces and moe_sum.
"""

import strix  # loads _C.so: torch.ops.strix.moe_bf16_* and strix._C
import torch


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
    _GEMM = strix._C.MOE_BF16_GEMM

    class StrixTritonExperts(TritonExperts):
        def _strix_ok(self, activation, expert_map) -> bool:
            """The gates on vLLM's side; moe_bf16_plan checks the tensors."""
            qc = self.quant_config
            return (
                not (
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
            route = None
            if self._strix_ok(activation, expert_map):
                # Tensor checks, then the floor (a performance gate: shapes
                # the tile table was not tuned for go back to Triton where it
                # wins), then the tile.
                route, bm, bn, _ = torch.ops.strix.moe_bf16_plan(
                    hidden_states, w1, w2, topk_ids
                )
            if route != _GEMM:
                return super().apply(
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
            cache3 = _resize_cache(workspace2, (slots, k))
            torch.ops.strix.moe_bf16_run(
                cache2,
                cache3,
                hidden_states,
                w1,
                w2,
                sorted_ids,
                expert_ids,
                num_post,
                topk_weights,
                top_k,
                bm,
                bn,
                activation.value,
                apply_router_weight_on_input,
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
            )

    return StrixTritonExperts


# Imported last: strix_vllm.moe imports this module for its re-exports.
from strix_vllm import moe as _moe  # noqa: E402,F401
