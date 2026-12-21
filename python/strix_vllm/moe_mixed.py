# SPDX-License-Identifier: GPL-3.0-only
"""Per-projection mixed MoE path: w13 in W4A16-G32(-H128-LUT16), w2 in W8A8(-H128).

gate_proj and up_proj stay group-quantized int4 (using `moe_decode` in decode
and `moe_gemm_w4a16[_lut16]` in prefill), while down_proj uses per-channel int8
weights with dynamic per-token int8 activations (`moe_w8a8_decode` for <= 16
tokens, `moe_act_quant_tok_i8` + `moe_gemm_w8a8` for larger batches).
"""

from __future__ import annotations

import strix  # noqa: F401  # loads _C.so ops
import torch

from strix_vllm import disabled, model_gate, strix_expert_flags


def _is_w4_group_scheme(scheme_dict: dict | None) -> bool:
    if not scheme_dict:
        return False
    wq = scheme_dict.get("weights")
    iq = scheme_dict.get("input_activations")
    fmt = scheme_dict.get("format")
    if wq is None or iq is not None:
        return False
    return (
        fmt == "pack-quantized"
        and getattr(wq, "num_bits", None) == 4
        and bool(getattr(wq, "symmetric", False))
        and getattr(getattr(wq, "strategy", None), "value", getattr(wq, "strategy", None)) == "group"
        and getattr(getattr(wq, "type", None), "value", getattr(wq, "type", None)) == "int"
        and getattr(wq, "group_size", None) in (16, 32, 64, 128)
    )


def _is_w8a8_channel_scheme(scheme_dict: dict | None) -> bool:
    if not scheme_dict:
        return False
    wq = scheme_dict.get("weights")
    iq = scheme_dict.get("input_activations")
    fmt = scheme_dict.get("format")
    if wq is None or iq is None:
        return False
    return (
        fmt == "int-quantized"
        and getattr(wq, "num_bits", None) == 8
        and bool(getattr(wq, "symmetric", False))
        and getattr(getattr(wq, "strategy", None), "value", getattr(wq, "strategy", None)) == "channel"
        and getattr(getattr(wq, "type", None), "value", getattr(wq, "type", None)) == "int"
        and getattr(iq, "num_bits", None) == 8
        and bool(getattr(iq, "symmetric", False))
        and bool(getattr(iq, "dynamic", False))
        and getattr(getattr(iq, "strategy", None), "value", getattr(iq, "strategy", None)) == "token"
        and getattr(getattr(iq, "type", None), "value", getattr(iq, "type", None)) == "int"
    )


def _make_mixed_w4w8_moe_method_cls():
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
        make_wna16_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )
    from vllm.model_executor.utils import replace_parameter, set_weight_attrs

    _, _, _W4_DECODE_MAX_TOKENS, _W8A8_DECODE_MAX_TOKENS, _, _ = (
        torch.ops.strix.moe_init()
    )

    class StrixMixedW4W8MoEMethod(CompressedTensorsMoEMethod):
        """MoE method with W4A16 group-quantized w13 and W8A8 channel-quantized w2."""

        is_monolithic = False

        def __init__(
            self,
            w13_weight_quant,
            w2_weight_quant,
            w2_input_quant,
            moe,
        ):
            super().__init__(moe)
            self.w13_weight_quant = w13_weight_quant
            self.w2_weight_quant = w2_weight_quant
            self.w2_input_quant = w2_input_quant
            self.group_size = int(w13_weight_quant.group_size)
            self._hadamard128, self._lut16 = strix_expert_flags()
            self._w4_decode_on = model_gate("moe_w4a16_decode")
            self._w8_decode_on = not disabled("moe_w8a8_decode") and _W8A8_DECODE_MAX_TOKENS > 0

        def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ) -> None:
            if hidden_size % self.group_size != 0 or hidden_size % 8 != 0:
                raise ValueError(
                    f"hidden_size ({hidden_size}) must be divisible by group_size ({self.group_size}) and 8"
                )
            w13_num_shards = 2 if self.moe.is_act_and_mul else 1
            w13_n = w13_num_shards * intermediate_size_per_partition
            num_groups_w13 = hidden_size // self.group_size

            w13_attrs = dict(extra_weight_attrs)
            w13_attrs.update(
                {"is_transposed": False, "quant_method": self.w13_weight_quant.strategy}
            )

            w13_weight = torch.nn.Parameter(
                torch.empty(num_experts, w13_n, hidden_size // 8, dtype=torch.int32),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_packed", w13_weight)
            set_weight_attrs(w13_weight, w13_attrs)

            w13_scale = torch.nn.Parameter(
                torch.ones(num_experts, w13_n, num_groups_w13, dtype=params_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_scale", w13_scale)
            set_weight_attrs(w13_scale, w13_attrs)

            w13_shape = torch.nn.Parameter(
                torch.empty(num_experts, 2),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_shape", w13_shape)
            set_weight_attrs(w13_shape, w13_attrs)

            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    dtype=torch.int8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_weight)
            set_weight_attrs(w2_weight, dict(extra_weight_attrs))

            w2_scale = torch.nn.Parameter(
                torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_scale", w2_scale)
            w2_scale_attrs = dict(extra_weight_attrs)
            w2_scale_attrs.update(
                {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
            )
            set_weight_attrs(w2_scale, w2_scale_attrs)

            layer.num_groups_w13 = num_groups_w13
            layer.a13_scale = None
            layer.a2_scale = None
            layer.w13_input_scale = None
            layer.w2_input_scale = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            w13_u8 = layer.w13_weight_packed.data.contiguous().view(torch.uint8)
            replace_parameter(layer, "w13_weight_packed", w13_u8)
            layer.w13_weight = layer.w13_weight_packed

            w2 = layer.w2_weight.data.contiguous()
            if not disabled("moe_pad"):
                w2 = torch.ops.strix.moe_pad_int8_rows(w2)
            replace_parameter(layer, "w2_weight", w2)

            self._hadamard128, self._lut16 = strix_expert_flags()
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)

        def get_fused_moe_quant_config(self, layer: torch.nn.Module):
            return make_wna16_moe_quant_config(
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                group_size=self.group_size,
                num_bits=4,
            )

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts,
            shared_experts_input: torch.Tensor | None,
        ) -> torch.Tensor:
            assert not self.is_monolithic
            if layer.expert_map is not None:
                raise RuntimeError("StrixMixedW4W8MoEMethod does not support expert_map")
            if getattr(layer, "apply_router_weight_on_input", False):
                raise RuntimeError(
                    "StrixMixedW4W8MoEMethod does not support apply_router_weight_on_input"
                )
            if shared_experts is not None:
                raise RuntimeError(
                    "StrixMixedW4W8MoEMethod does not support shared_experts"
                )
            if layer.activation != MoEActivation.SILU:
                raise RuntimeError(
                    f"StrixMixedW4W8MoEMethod supports SILU activation only, got {layer.activation}"
                )
            if x.dtype != torch.bfloat16 or x.dim() != 2:
                raise RuntimeError(
                    f"StrixMixedW4W8MoEMethod expects 2-D bfloat16 hidden states, got {x.dtype} {tuple(x.shape)}"
                )

            tokens, hidden = x.shape
            top_k = topk_ids.size(1)
            slots = tokens * top_k
            w1 = layer.w13_weight_packed
            s1 = layer.w13_weight_scale
            w2 = layer.w2_weight
            e, n13, _ = w1.shape
            inter = n13 // 2
            s2 = layer.w2_weight_scale.reshape(e, hidden)
            ids_i32 = (
                topk_ids
                if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
                else topk_ids.to(torch.int32).contiguous()
            )

            x_in = x
            if self._hadamard128:
                x_in = torch.empty_like(x)
                torch.ops.strix.hadamard128(x, x_in)

            cache2 = torch.empty((slots, inter), dtype=torch.bfloat16, device=x.device)

            w13_dec_shape_ok = (
                self._w4_decode_on
                and not disabled("moe_w4a16_decode")
                and inter % 32 == 0
                and (
                    (self.group_size in (16, 32) and hidden == 2048)
                    or (
                        not self._lut16
                        and (
                            (self.group_size == 64 and hidden == 2048)
                            or (self.group_size == 128 and hidden in (2048, 2560))
                        )
                    )
                )
                and s1.dtype in (torch.bfloat16, torch.float16)
                and s1.is_contiguous()
                and w1.stride(1) == hidden // 2
            )
            if (
                0 < tokens <= _W4_DECODE_MAX_TOKENS
                and w13_dec_shape_ok
                and x_in.stride(1) == 1
                and x_in.stride(0) % 8 == 0
                and x_in.data_ptr() % 16 == 0
            ):
                mode = "w4_lut16" if self._lut16 else "w4"
                torch.ops.strix.moe_decode(
                    cache2,
                    x_in,
                    w1,
                    s1,
                    ids_i32,
                    None,
                    top_k,
                    mode,
                    "silu",
                )
            else:
                bm, bn = torch.ops.strix.moe_strix_blocks(tokens)
                srt, eid, npost = moe_align_block_size(topk_ids, bm, e)
                gemm = (
                    torch.ops.strix.moe_gemm_w4a16_lut16
                    if self._lut16
                    else torch.ops.strix.moe_gemm_w4a16
                )
                gemm(
                    cache2,
                    x_in,
                    w1,
                    s1,
                    srt,
                    eid,
                    npost,
                    None,
                    top_k,
                    bm,
                    bn,
                    True,
                    "silu",
                    self.group_size,
                )

            if self._hadamard128:
                torch.ops.strix.hadamard128(cache2, cache2)

            cache3 = torch.empty((slots, hidden), dtype=torch.bfloat16, device=x.device)
            weights = (
                None
                if layer.apply_router_weight_on_input
                else topk_weights.reshape(-1).to(torch.float32).contiguous()
            )
            if (
                0 < tokens <= _W8A8_DECODE_MAX_TOKENS
                and self._w8_decode_on
                and inter % 16 == 0
                and hidden % 16 == 0
            ):
                torch.ops.strix.moe_w8a8_decode(
                    cache3,
                    cache2,
                    None,
                    w2,
                    s2,
                    ids_i32,
                    weights,
                    1,
                    False,
                )
            else:
                bm8, bn8 = torch.ops.strix.moe_w8a8_blocks(tokens, top_k, e)
                srt8, eid8, npost8 = moe_align_block_size(topk_ids, bm8, e)
                q2 = torch.empty((slots, inter), dtype=torch.int8, device=x.device)
                sq2 = torch.empty((slots,), dtype=torch.float32, device=x.device)
                torch.ops.strix.moe_act_quant_tok_i8(cache2, q2, sq2)
                torch.ops.strix.moe_gemm_w8a8(
                    cache3,
                    q2,
                    sq2,
                    w2,
                    s2,
                    srt8,
                    eid8,
                    npost8,
                    weights,
                    1,
                    bm8,
                    bn8,
                    False,
                )

            output = torch.empty_like(x)
            ops.moe_sum(cache3.view(tokens, top_k, hidden), output)
            return output

    return StrixMixedW4W8MoEMethod


def maybe_mixed_w4w8_moe_method(quant_config, layer: torch.nn.Module, layer_name: str):
    """Return StrixMixedW4W8MoEMethod when gate/up are W4A16-group and down is W8A8."""
    gate = getattr(layer, "ckpt_gate_proj_name", None)
    up = getattr(layer, "ckpt_up_proj_name", None)
    down = getattr(layer, "ckpt_down_proj_name", None)
    if not (gate and up and down):
        return None
    quant_config._add_fused_moe_to_target_scheme_map()
    s_gate = quant_config.get_scheme_dict(layer, f"{layer_name}.0.{gate}")
    s_up = quant_config.get_scheme_dict(layer, f"{layer_name}.0.{up}")
    s_down = quant_config.get_scheme_dict(layer, f"{layer_name}.0.{down}")
    if s_gate != s_up:
        return None
    if not (_is_w4_group_scheme(s_gate) and _is_w8a8_channel_scheme(s_down)):
        return None
    cls = _make_mixed_w4w8_moe_method_cls()
    return cls(
        s_gate["weights"],
        s_down["weights"],
        s_down["input_activations"],
        layer.moe_config,
    )
