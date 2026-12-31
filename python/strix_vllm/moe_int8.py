# SPDX-License-Identifier: GPL-3.0-only
"""The int8 W8A8 expert path of `strix_vllm.moe`: `StrixInt8Experts` (decode
`moe_w8a8_decode`, prefill `moe_gemm_w8a8`).

The routing, the tensor checks and the kernel calls are C++
(csrc/dispatch/moe_fp8_int8.cpp): torch.ops.strix.moe_int8_plan picks the
route and the tile (moe_w8a8_blocks), moe_int8_decode_run and
moe_int8_prefill_run call the kernels. This class keeps the vLLM side: the
checks on vLLM attributes, moe_align_block_size, _resize_cache, moe_sum, the
Triton fallback and the warning text. A hot-A/B candidate overrides the C++
pieces at the dispatcher (bench/model/hot_candidates/_override.py).
"""

import os

import strix  # loads _C.so: torch.ops.strix.moe_int8_* and strix._C.MOE_INT8_*
import torch

from strix_vllm import npu_moe, strix_expert_flags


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
        _strix_hadamard128 = False
        _w8a16 = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._strix_hadamard128, _ = strix_expert_flags()
            self._w8a16 = os.environ.get("STRIX_MOE_INT8_W8A16", "") == "1"
            if self._strix_hadamard128 or self._w8a16:
                self._decode = True
                self._prefill = True

        @property
        def expects_unquantized_inputs(self) -> bool:
            # With the decode or prefill path, the prepare step leaves the
            # input bf16: moe_w8a8_decode quantizes it per token as it stages
            # the rows (vLLM's per_token_quant_int8 rule, one launch fewer per
            # layer), the prefill route keeps it bf16, and the TritonExperts
            # fallback quantizes it itself in apply().
            return self._decode or self._prefill or super().expects_unquantized_inputs

        def _gates(self, activation, expert_map) -> str:
            """Both routes' checks on vLLM attributes, for moe_int8_plan
            (which checks the tensors): the names of those that fail."""
            checks = {
                "int8_w8a8": self.quant_config.use_int8_w8a8,
                # The kernels quantize the w2 input per row; a per-tensor
                # activation scheme would need the reference's tensor scale.
                "per_token": self.per_act_token_quant and self.block_shape is None,
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation == MoEActivation.SILU
                and self.activation_config.clamp_limit is None,
            }
            return ",".join(name for name, ok in checks.items() if not ok)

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
            route, bm, bn, why = torch.ops.strix.moe_int8_plan(
                hidden_states,
                a1q_scale,
                a2_scale,
                w1,
                w2,
                self.w1_scale,
                self.w2_scale,
                topk_ids,
                self._decode,
                self._prefill,
                self._gates(activation, expert_map),
                self._strix_hadamard128,
                self._w8a16,
            )
            if why:
                from vllm.logger import init_logger

                for line in why.split("\n"):
                    init_logger("vllm.strix").warning_once(
                        line
                        + f" | act {hidden_states.dtype} w1 {tuple(w1.shape)} "
                        + f"w2 {tuple(w2.shape)} block {self.block_shape}"
                    )
            if route == strix._C.MOE_INT8_ROUTE_TRITON:
                if self._strix_hadamard128 or self._w8a16:
                    raise RuntimeError(
                        "strix hadamard128/w8a16 int8 checkpoint cannot fall back to Triton "
                        f"({why!r})"
                    )
                return parent.apply(**fallback)
            # Both routes: then vLLM's moe_sum over cache3.
            tokens, top_k = topk_ids.shape
            n, k = w1.size(1), w2.size(1)
            slots = tokens * top_k
            if route == strix._C.MOE_INT8_ROUTE_DECODE:
                # <= 16 tokens, routed from topk_ids (no moe_align_block_size).
                cache2 = _resize_cache(workspace13, (slots, n // 2))
                cache3 = _resize_cache(workspace2, (slots, k))
                torch.ops.strix.moe_int8_decode_run(
                    cache2,
                    cache3,
                    hidden_states,
                    a1q_scale,
                    w1,
                    w2,
                    self.w1_scale,
                    self.w2_scale,
                    topk_weights,
                    topk_ids,
                    apply_router_weight_on_input,
                    self._strix_hadamard128,
                    self._w8a16,
                )
            else:
                sorted_ids, expert_ids, num_post = moe_align_block_size(
                    topk_ids, bm, w1.size(0)
                )
                cache2 = _resize_cache(workspace13, (slots, n // 2))
                cache3 = _resize_cache(workspace2, (slots, k))
                moe_ctx = npu_moe.active()
                if (
                    moe_ctx is not None
                    and hidden_states.dtype == torch.bfloat16
                    and a1q_scale is None
                ):
                    e_cnt = w1.size(0)
                    s1_2d = self.w1_scale.reshape(e_cnt, n)
                    s2_2d = self.w2_scale.reshape(e_cnt, k)
                    weights_f32 = (
                        None
                        if apply_router_weight_on_input
                        else topk_weights.reshape(-1).to(torch.float32).contiguous()
                    )
                    had128 = self._strix_hadamard128
                    w8a16 = self._w8a16
                    x_h128 = None
                    cache2_npu = cache2
                    if had128:
                        x_h128 = torch.empty_like(hidden_states)
                        torch.ops.strix.hadamard128(hidden_states, x_h128)
                        c2_elems = slots * (n // 2)
                        flat_w13 = workspace13.reshape(-1)
                        if flat_w13.numel() >= 2 * c2_elems:
                            cache2_npu = flat_w13[c2_elems : 2 * c2_elems].view(slots, n // 2)
                        else:
                            cache2_npu = torch.empty_like(cache2)

                    def _run_gpu(s_ids, e_ids, n_p):
                        if w8a16:
                            a_in = x_h128 if had128 else hidden_states
                            torch.ops.strix.moe_gemm_i8_w8a16(
                                cache2,
                                a_in,
                                w1,
                                s1_2d,
                                s_ids,
                                e_ids,
                                n_p,
                                None,
                                top_k,
                                bm,
                                bn,
                                True,
                                "silu",
                            )
                            if had128:
                                torch.ops.strix.hadamard128(cache2, cache2)
                            torch.ops.strix.moe_gemm_i8_w8a16(
                                cache3,
                                cache2,
                                w2,
                                s2_2d,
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
                            return
                        torch.ops.strix.moe_int8_prefill_run(
                            cache2,
                            cache3,
                            hidden_states,
                            a1q_scale,
                            w1,
                            w2,
                            self.w1_scale,
                            self.w2_scale,
                            s_ids,
                            e_ids,
                            n_p,
                            topk_weights,
                            topk_ids,
                            bm,
                            bn,
                            apply_router_weight_on_input,
                            had128,
                            False,
                        )

                    def _run_w2(s_ids, e_ids, n_p):
                        if had128:
                            torch.ops.strix.hadamard128(cache2_npu, cache2_npu)
                        if w8a16:
                            torch.ops.strix.moe_gemm_i8_w8a16(
                                cache3,
                                cache2_npu,
                                w2,
                                s2_2d,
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
                        else:
                            q2 = torch.empty(
                                (slots, n // 2), dtype=torch.int8, device=hidden_states.device
                            )
                            sq2 = torch.empty(
                                (slots,), dtype=torch.float32, device=hidden_states.device
                            )
                            torch.ops.strix.act_quant_per_token_i8(cache2_npu, q2, sq2)
                            torch.ops.strix.moe_gemm_w8a8(
                                cache3,
                                q2,
                                sq2,
                                w2,
                                s2_2d,
                                s_ids,
                                e_ids,
                                n_p,
                                weights_f32,
                                1,
                                bm,
                                bn,
                                False,
                            )

                    if npu_moe.run_split(
                        moe_ctx,
                        hidden_states,
                        topk_ids,
                        sorted_ids,
                        expert_ids,
                        num_post,
                        bm,
                        0,  # SiLU
                        cache2_npu,
                        _run_gpu,
                        _run_w2,
                        x_h128=x_h128,
                    ):
                        self.moe_sum(cache3.view(tokens, top_k, k), output, topk_ids, None)
                        return
                torch.ops.strix.moe_int8_prefill_run(
                    cache2,
                    cache3,
                    hidden_states,
                    a1q_scale,
                    w1,
                    w2,
                    self.w1_scale,
                    self.w2_scale,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    topk_weights,
                    topk_ids,
                    bm,
                    bn,
                    apply_router_weight_on_input,
                    self._strix_hadamard128,
                    self._w8a16,
                )
            self.moe_sum(cache3.view(tokens, top_k, k), output, topk_ids, None)

    return StrixInt8Experts
