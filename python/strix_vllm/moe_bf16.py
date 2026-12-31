# SPDX-License-Identifier: GPL-3.0-only
"""The BF16 expert path of `strix_vllm.moe`: `StrixTritonExperts`.

Gated SiLU/GELU-tanh experts use `moe_gemm_bf16` with the nonlinearity fused
into w13. Cascade's architecture-gated non-gated ReLU² experts use the same
full-width grouped path at every batch size. The direct `moe_decode` mode
`"bf16"` path is opt-in with `STRIX_ENABLE=moe_bf16_decode`.

The routing and the kernel calls are C++ (csrc/dispatch/moe_bf16_wna16.cpp):
`torch.ops.strix.moe_bf16_plan` checks the tensors, applies the measured
floor and picks the tile (through the shared policy ops, which a hot-A/B
candidate overrides at the dispatcher), and `moe_bf16_run` makes both GEMM
calls. This class keeps the gates on vLLM attributes, the fallback to vLLM's
TritonExperts, and vLLM's moe_align_block_size, workspaces and moe_sum.
"""

import strix  # loads _C.so: torch.ops.strix.moe_bf16_* and strix._C
import torch

from strix_vllm import disabled, model_gate, npu_moe


def _relu2_gate() -> bool:
    """Whether Cascade's ReLU² route is active in this process.

    Some forward/graph worker contexts do not have a current VllmConfig, so
    model_gate sees an unknown architecture even though the Cascade plugin was
    already activated. The activated-plugin set is the authoritative fallback
    for that context; explicit disable still wins everywhere.
    """
    if model_gate("moe_gemm_relu2"):
        return True
    if disabled("moe_gemm_relu2"):
        return False
    from strix_vllm import _activated_plugins

    return "cascade" in _activated_plugins


def _bf16_decode_opt_in() -> bool:
    """The direct BF16 decode kernel is experimental; grouped WMMA is faster
    at Cascade's decode shapes and is the default native path."""
    from strix_vllm import _env_names

    return "moe_bf16_decode" in _env_names("STRIX_ENABLE") and not disabled(
        "moe_bf16_decode"
    )


def _relu2_decode_ok(w1, w2, activation, tokens: int) -> bool:
    """Whether both BF16 decode geometries are present in the kernel registry."""
    if tokens > 16:
        return False
    for weight, act in ((w1, activation.value), (w2, "none")):
        if (
            strix.select(
                "moe_relu2_bf16_decode",
                silu_mul=False,
                dtype="bf16",
                weight_dtype="bf16",
                quant="none",
                activation=act,
                tokens=tokens,
                k=weight.size(2),
                n=weight.size(1),
            )
            is None
        ):
            return False
    return True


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
                and (
                    activation in _FUSED
                    or (
                        activation == MoEActivation.RELU2_NO_MUL
                        and _moe._relu2_gate()
                    )
                )
                and self.activation_config.clamp_limit is None
            )

        def _apply_draft_quant(
            self,
            dq,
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
        ) -> bool:
            kind, s1, s2, group = dq
            num_tokens, top_k = hidden_states.size(0), topk_ids.size(1)
            n, k = w1.size(1), w2.size(1)
            slots = num_tokens * top_k
            if kind == "w4":
                route, bm, bn, _ = torch.ops.strix.moe_wna16_plan(
                    hidden_states,
                    w1,
                    w2,
                    s1,
                    s2,
                    topk_ids,
                    group,
                    activation.value,
                    False,  # w4a8
                    True,   # w4_decode
                    True,   # gates_ok
                    False,  # hadamard128
                    False,  # lut16
                )
                if route not in (
                    strix._C.MOE_WNA16_W4_DECODE,
                    strix._C.MOE_WNA16_W4A16,
                ):
                    return False
                sorted_ids = expert_ids = num_post = None
                if route != strix._C.MOE_WNA16_W4_DECODE:
                    sorted_ids, expert_ids, num_post = moe_align_block_size(
                        topk_ids, bm, w1.size(0)
                    )
                cache2 = _resize_cache(workspace13, (slots, n // 2))
                cache3 = _resize_cache(workspace2, (slots, k))
                torch.ops.strix.moe_wna16_run(
                    cache2,
                    cache3,
                    hidden_states,
                    w1,
                    w2,
                    s1,
                    s2,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    topk_weights,
                    topk_ids,
                    route,
                    bm,
                    bn,
                    group,
                    activation.value,
                    apply_router_weight_on_input,
                    False,
                    False,
                    False,
                )
                self.moe_sum(
                    cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
                )
                return True
            if kind == "w8":
                route, bm, bn, _ = torch.ops.strix.moe_int8_plan(
                    hidden_states,
                    None,
                    None,
                    w1,
                    w2,
                    s1,
                    s2,
                    topk_ids,
                    True,   # decode
                    True,   # prefill
                    "",     # gates
                    False,  # hadamard128
                    True,   # w8a16
                )
                if route == strix._C.MOE_INT8_ROUTE_TRITON:
                    return False
                cache2 = _resize_cache(workspace13, (slots, n // 2))
                cache3 = _resize_cache(workspace2, (slots, k))
                if route == strix._C.MOE_INT8_ROUTE_DECODE:
                    torch.ops.strix.moe_int8_decode_run(
                        cache2,
                        cache3,
                        hidden_states,
                        None,
                        w1,
                        w2,
                        s1,
                        s2,
                        topk_weights,
                        topk_ids,
                        apply_router_weight_on_input,
                        False,
                        True,
                    )
                else:
                    sorted_ids, expert_ids, num_post = moe_align_block_size(
                        topk_ids, bm, w1.size(0)
                    )
                    torch.ops.strix.moe_int8_prefill_run(
                        cache2,
                        cache3,
                        hidden_states,
                        None,
                        w1,
                        w2,
                        s1,
                        s2,
                        sorted_ids,
                        expert_ids,
                        num_post,
                        topk_weights,
                        topk_ids,
                        bm,
                        bn,
                        apply_router_weight_on_input,
                        False,
                        True,
                    )
                self.moe_sum(
                    cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
                )
                return True
            return False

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
            dq = getattr(self, "_strix_draft_quant", None)
            if dq is not None and self._apply_draft_quant(
                dq,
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
                return
            route = None
            if self._strix_ok(activation, expert_map):
                # Tensor checks, then the floor (a performance gate: shapes
                # the tile table was not tuned for go back to Triton where it
                # wins), then the tile.
                route, bm, bn, _ = torch.ops.strix.moe_bf16_plan(
                    hidden_states,
                    w1,
                    w2,
                    topk_ids,
                    activation.value if activation is not None else "silu",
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
            slots = num_tokens * top_k
            if (
                activation == MoEActivation.RELU2_NO_MUL
                and num_tokens <= 16
                and not disabled("moe_decode")
                and _moe._bf16_decode_opt_in()
                and _moe._relu2_decode_ok(w1, w2, activation, num_tokens)
            ):
                # Non-gated ReLU² keeps the full intermediate width. The
                # decode kernels route from topk_ids directly and do not need
                # moe_align_block_size or a weight-scale tensor.
                cache2 = _resize_cache(workspace13, (slots, n))
                cache3 = _resize_cache(workspace2, (slots, k))
                torch.ops.strix.moe_decode_pair(
                    cache2,
                    cache3,
                    hidden_states,
                    w1,
                    w2,
                    None,
                    None,
                    topk_weights,
                    topk_ids,
                    activation.value,
                    apply_router_weight_on_input,
                    "bf16",
                )
                self.moe_sum(
                    cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
                )
                return
            sorted_ids, expert_ids, num_post = moe_align_block_size(
                topk_ids, bm, num_experts
            )
            # Gated activations halve N; non-gated ReLU² keeps it. vLLM's
            # adjust_N_for_activation returns the correct extent for both.
            cache2 = _resize_cache(
                workspace13, (slots, self.adjust_N_for_activation(n, activation))
            )
            cache3 = _resize_cache(workspace2, (slots, k))
            moe_ctx = npu_moe.active()
            if moe_ctx is not None and activation in _FUSED:
                act_kind = 1 if activation == MoEActivation.GELU_TANH else 0
                weights_f32 = (
                    None
                    if apply_router_weight_on_input
                    else topk_weights.reshape(-1).to(torch.float32)
                )

                def _run_gpu(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_bf16_run(
                        cache2,
                        cache3,
                        hidden_states,
                        w1,
                        w2,
                        s_ids,
                        e_ids,
                        n_p,
                        topk_weights,
                        top_k,
                        bm,
                        bn,
                        activation.value,
                        apply_router_weight_on_input,
                    )

                def _run_w2(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_gemm_bf16(
                        cache3,
                        cache2,
                        w2,
                        s_ids,
                        e_ids,
                        n_p,
                        weights_f32,
                        1,
                        bm,
                        bn,
                        False,
                        "silu",
                    )

                if npu_moe.run_split(
                    moe_ctx,
                    hidden_states,
                    topk_ids,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    bm,
                    act_kind,
                    cache2,
                    _run_gpu,
                    _run_w2,
                ):
                    self.moe_sum(
                        cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
                    )
                    return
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
