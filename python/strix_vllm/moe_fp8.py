# SPDX-License-Identifier: GPL-3.0-only
"""The FP8 expert path of `strix_vllm.moe`: `StrixFp8Experts` (`moe_gemm_fp8`,
`moe_gemm_fp8_raw`, the raw decode route).

The routing, the tensor checks and the kernel calls are C++
(csrc/dispatch/moe_fp8_int8.cpp): torch.ops.strix.moe_fp8_plan picks the
route and the tile, moe_fp8_run calls the kernels. This class keeps the vLLM
side: the checks on vLLM attributes, moe_align_block_size, _resize_cache,
moe_sum, the Triton fallback and the warning text. A hot-A/B candidate
overrides the C++ pieces at the dispatcher (bench/model/hot_candidates/
_override.py). The remaining shared names (constants, `register()`) stay in
`strix_vllm.moe`; this module reaches them as `_moe.<name>` at call time.
"""

import strix  # loads _C.so: torch.ops.strix.moe_fp8_* and strix._C.MOE_FP8_*
import torch

from strix_vllm import (
    fp16_activations_ok,
    fp16_intermediate_unsafe,
    npu_moe,
)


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
            self._decode = decode and _moe._FP8_DECODE_MAX_TOKENS > 0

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
            return (
                torch.ops.strix.moe_pad_fp8_rows(w13),
                torch.ops.strix.moe_pad_fp8_rows(w2),
                w13_scale,
                w2_scale,
            )

        def _gates(self, activation, expert_map, a1q_scale) -> str:
            """The strix path's checks on vLLM attributes, for moe_fp8_plan
            (which checks the tensors): the names of those that fail."""
            checks = {
                "act": a1q_scale is None,  # and bf16 activations
                "fp8_w8a8": self.quant_config.use_fp8_w8a8,
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation in _FUSED,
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
            route, bm, bn, why = torch.ops.strix.moe_fp8_plan(
                hidden_states,
                w1,
                w2,
                self.w1_scale,
                self.w2_scale,
                topk_ids,
                self.block_shape,
                activation.value,
                self._raw,
                self._raw_w2,
                self._decode,
                self._gates(activation, expert_map, a1q_scale),
            )
            if why:
                from vllm.logger import init_logger

                init_logger("vllm.strix").warning_once(
                    why
                    + f" | act {hidden_states.dtype} block {self.block_shape}"
                    + f" w1 {tuple(w1.shape)} w2 {tuple(w2.shape)}"
                    + f" s1 {None if self.w1_scale is None else tuple(self.w1_scale.shape)}"
                    + f" s2 {None if self.w2_scale is None else tuple(self.w2_scale.shape)}"
                )
            if route == strix._C.MOE_FP8_ROUTE_TRITON:
                return parent.apply(**fallback)
            decode_route = route == strix._C.MOE_FP8_ROUTE_DECODE
            n, k = w1.size(1), w2.size(1)
            if decode_route:
                tokens, top_k = topk_ids.shape
                sorted_ids = expert_ids = num_post = None
            else:
                tokens, top_k = hidden_states.size(0), topk_ids.size(1)
                sorted_ids, expert_ids, num_post = moe_align_block_size(
                    topk_ids, bm, w1.size(0)
                )
            slots = tokens * top_k
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            cache3 = _resize_cache(workspace2, (slots, k))
            moe_ctx = npu_moe.active()
            if (
                moe_ctx is not None
                and not decode_route
                and route == strix._C.MOE_FP8_ROUTE_GEMM
                and activation in (MoEActivation.SILU, MoEActivation.GELU_TANH)
            ):
                act_kind = 1 if activation == MoEActivation.GELU_TANH else 0
                weights_f32 = (
                    None
                    if apply_router_weight_on_input
                    else topk_weights.reshape(-1).to(torch.float32)
                )
                s2_norm = (
                    self.w2_scale.to(torch.float32).contiguous()
                    if self.block_shape
                    else self.w2_scale.reshape(w2.size(0), w2.size(1)).contiguous()
                )

                def _run_gpu(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_fp8_run(
                        cache2,
                        cache3,
                        hidden_states,
                        w1,
                        w2,
                        self.w1_scale,
                        self.w2_scale,
                        self.block_shape,
                        topk_weights,
                        topk_ids,
                        s_ids,
                        e_ids,
                        n_p,
                        route,
                        bm,
                        bn,
                        activation.value,
                        apply_router_weight_on_input,
                        self._raw,
                        self._raw_w2,
                    )

                def _run_w2(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_gemm_fp8(
                        cache3,
                        cache2,
                        w2,
                        s2_norm,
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
                        cache3.view(tokens, top_k, k),
                        output,
                        topk_ids,
                        expert_map,
                    )
                    return
            torch.ops.strix.moe_fp8_run(
                cache2,
                cache3,
                hidden_states,
                w1,
                w2,
                self.w1_scale,
                self.w2_scale,
                self.block_shape,
                topk_weights,
                topk_ids,
                sorted_ids,
                expert_ids,
                num_post,
                route,
                bm,
                bn,
                activation.value,
                apply_router_weight_on_input,
                self._raw,
                self._raw_w2,
            )
            self.moe_sum(
                cache3.view(tokens, top_k, k),
                output,
                topk_ids,
                None if decode_route else expert_map,
            )

    return StrixFp8Experts


# Imported last: strix_vllm.moe imports this module for its re-exports.
from strix_vllm import moe as _moe  # noqa: E402
