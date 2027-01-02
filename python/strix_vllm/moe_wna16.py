# SPDX-License-Identifier: GPL-3.0-only
"""The int4 (compressed-tensors WNA16) expert path of `strix_vllm.moe`:
`StrixTritonWNA16Experts` (`moe_gemm_w4a16`, the w4 decode route, `moe_w4a8`
prefill).

The routing and the kernel calls are C++ (csrc/dispatch/moe_bf16_wna16.cpp):
`torch.ops.strix.moe_wna16_plan` checks the tensors, applies the measured
floor and picks the route (w4 decode, w4a8 or w4a16) and its tile, through
the shared policy ops and this family's gates (`moe_w4_decode_ok`,
`moe_w4a8_ok`), which a hot-A/B candidate overrides at the dispatcher;
`moe_wna16_run` makes the kernel calls. This class keeps the gates on vLLM
attributes (combined with the plan's failed checks into one warning), the
fallback to vLLM's TritonWNA16Experts, and vLLM's moe_align_block_size,
workspaces and moe_sum.
"""

import os

import strix  # loads _C.so: torch.ops.strix.moe_wna16_* and strix._C
import torch

from strix_vllm import disabled, model_gate, npu_moe, strix_expert_flags


def _can_atomic_out(x, w1, w2, s1, s2, cache2, output, bm, bn) -> bool:
    """Opt-in STRIX_MOE_ATOMIC_OUT=1 gate: mirrors pair_ok() in
    csrc/dispatch/moe_bf16_wna16.cpp plus the [T, H] bf16 output checks."""
    if os.environ.get("STRIX_MOE_ATOMIC_OUT") != "1":
        return False
    if not ((bm == 64 and bn in (256, 128)) or (bm == 128 and bn == 128)):
        return False
    if disabled("moe_w4a8_pair") or not hasattr(torch.ops.strix, "moe_w4a8_pair"):
        return False
    return (
        x.size(1) % 256 == 0
        and w1.size(1) % 256 == 0
        and (w2.size(2) * 2) % 256 == 0
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w1.stride(2) == 1
        and w1.stride(1) % 16 == 0
        and w1.stride(0) % 16 == 0
        and w1.data_ptr() % 16 == 0
        and w2.stride(2) == 1
        and w2.stride(1) % 16 == 0
        and w2.stride(0) % 16 == 0
        and w2.data_ptr() % 16 == 0
        and s1.dtype in (torch.bfloat16, torch.float16)
        and s1.dtype == s2.dtype
        and s1.stride(2) == 1
        and s2.stride(2) == 1
        and cache2.is_contiguous()
        and cache2.data_ptr() % 16 == 0
        and output.dtype == torch.bfloat16
        and output.dim() == 2
        and output.size(0) == x.size(0)
        and output.size(1) == w2.size(1)
        and output.stride(1) == 1
        and output.stride(0) % 8 == 0
        and output.data_ptr() % 16 == 0
    )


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
    _C = strix._C
    _TRITON, _FLOOR = _C.MOE_WNA16_TRITON, _C.MOE_WNA16_FLOOR
    _W4_DECODE, _W4A8 = _C.MOE_WNA16_W4_DECODE, _C.MOE_WNA16_W4A8
    _U8_TRITON = getattr(_C, "MOE_U8_W8A16_TRITON", 0)
    _U8_DECODE = getattr(_C, "MOE_U8_W8A16_DECODE", 1)
    _U8_GEMM = getattr(_C, "MOE_U8_W8A16_GEMM", 2)
    # The checks of the fallback warning, in its order: the tensor ones come
    # from moe_wna16_plan's `why`, the others are the gates below.
    _CHECKS = (
        "2d",
        "act_dtype",
        "w1_uint8",
        "w2_uint8",
        "int4",
        "act_scales",
        "zero_point",
        "group",
        "scales",
        "bias",
        "lora",
        "expert_map",
        "activation",
        "w13_row",
        "w2_row",
    )

    class StrixTritonWNA16Experts(TritonWNA16Experts):
        _strix_hadamard128 = False
        _strix_lut16 = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Built while vLLM's config names the model; see ARCH_GATED.
            self._strix_w4a8 = model_gate("moe_w4a8")
            self._strix_w4_decode = model_gate("moe_w4a16_decode")
            self._strix_hadamard128, self._strix_lut16 = strix_expert_flags()

        def _strix_gates(self, activation, expert_map, a1q_scale, a2_scale, group):
            """The gates on vLLM's side (name -> ok); moe_wna16_plan checks
            the tensors."""
            qc = self.quant_config
            return {
                "int4": qc.use_int4_w4a16,
                "act_scales": a1q_scale is None and a2_scale is None,
                "zero_point": self.w1_zp is None and self.w2_zp is None,
                "group": group in (16, 32, 64, 128),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation in _FUSED,
            }

        def _apply_u8_w8a16(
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
            """Compressed-tensors W8A16 (excess-128 uint8, per-group scales)
            expert path: routes <= 16 tokens to the u8_w8a16 decode route and
            larger batches to moe_gemm_u8_w8a16 (V2 BF16 WMMA)."""
            bs = self.block_shape
            group = None if not bs or len(bs) < 2 else bs[1]
            s1, s2 = self.w1_scale, self.w2_scale
            gates = {
                "act_scales": a1q_scale is None and a2_scale is None,
                "zero_point": self.w1_zp is None and self.w2_zp is None,
                "group": group in (16, 32, 64, 128),
                "bias": self.w1_bias is None and self.w2_bias is None,
                "lora": self._lora_context is None,
                "expert_map": expert_map is None,
                "activation": activation in _FUSED,
            }
            bad = {name for name, ok in gates.items() if not ok}
            gsize = 0 if bad else int(bs[1])
            if hasattr(torch.ops.strix, "moe_u8_w8a16_plan"):
                route, bm, bn, why = torch.ops.strix.moe_u8_w8a16_plan(
                    hidden_states,
                    w1,
                    w2,
                    s1,
                    s2,
                    topk_ids,
                    gsize,
                    activation.value,
                    not bad,
                )
            else:
                route, bm, bn, why = _U8_TRITON, 0, 0, "no_op"
            if route == _U8_TRITON:
                if why != "disabled":
                    bad |= set(why.split(", ")) if why else set()
                    from vllm.logger import init_logger

                    init_logger("vllm.strix").warning_once(
                        "moe_u8_w8a16 falls back to Triton: "
                        + ", ".join(sorted(bad))
                        + f" (group={group}, w1={w1.dtype}, "
                        + f"scales={None if s1 is None else s1.dtype}/"
                        + f"{None if s2 is None else s2.dtype})"
                    )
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
            num_tokens, top_k = hidden_states.size(0), topk_ids.size(1)
            n, k = w1.size(1), w2.size(1)
            slots = num_tokens * top_k
            sorted_ids = expert_ids = num_post = None
            if route != _U8_DECODE:
                sorted_ids, expert_ids, num_post = moe_align_block_size(
                    topk_ids, bm, w1.size(0)
                )
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            cache3 = _resize_cache(workspace2, (slots, k))
            moe_ctx = npu_moe.active()
            if moe_ctx is not None and route == _U8_GEMM and activation in _FUSED:
                act_kind = 1 if activation == MoEActivation.GELU_TANH else 0
                weights_f32 = (
                    None
                    if apply_router_weight_on_input
                    else topk_weights.reshape(-1).to(torch.float32)
                )

                def _run_gpu(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_u8_w8a16_run(
                        cache2,
                        cache3,
                        hidden_states,
                        w1,
                        w2,
                        s1,
                        s2,
                        s_ids,
                        e_ids,
                        n_p,
                        topk_weights,
                        topk_ids,
                        route,
                        bm,
                        bn,
                        gsize,
                        activation.value,
                        apply_router_weight_on_input,
                    )

                def _run_w2(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_gemm_u8_w8a16(
                        cache3,
                        cache2,
                        w2,
                        s2,
                        s_ids,
                        e_ids,
                        n_p,
                        weights_f32,
                        1,
                        bm,
                        bn,
                        False,
                        "silu",
                        gsize,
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
            torch.ops.strix.moe_u8_w8a16_run(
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
                gsize,
                activation.value,
                apply_router_weight_on_input,
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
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
            if (
                self.quant_config.use_int8_w8a16
                and not self.quant_config.use_int4_w4a16
                and not self._strix_hadamard128
                and not self._strix_lut16
            ):
                return self._apply_u8_w8a16(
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
            # Not quant_config.group_size: the experts see a FusedMoEQuantConfig,
            # whose WNA16 group is encoded as block_shape = [0, group].
            bs = self.block_shape
            group = None if not bs or len(bs) < 2 else bs[1]
            s1, s2 = self.w1_scale, self.w2_scale
            bad = {
                name
                for name, ok in self._strix_gates(
                    activation, expert_map, a1q_scale, a2_scale, group
                ).items()
                if not ok
            }
            # int(block_shape[1]) once the group gate passed (0 otherwise:
            # the plan routes nothing then).
            gsize = 0 if bad else int(bs[1])
            route, bm, bn, why = torch.ops.strix.moe_wna16_plan(
                hidden_states,
                w1,
                w2,
                s1,
                s2,
                topk_ids,
                gsize,
                activation.value,
                self._strix_w4a8,
                self._strix_w4_decode,
                not bad,
                self._strix_hadamard128,
                self._strix_lut16,
            )
            if route in (_TRITON, _FLOOR):
                if self._strix_hadamard128 or self._strix_lut16:
                    raise RuntimeError(
                        "strix hadamard128/lut16 W4A16 checkpoint cannot fall back to "
                        f"Triton/floor (route={route}, bad={sorted(bad)}, why={why!r})"
                    )
                if route == _TRITON:
                    bad |= set(why.split(", ")) if why else set()
                    # Once per process: a silent fallback is how the first
                    # version of this hook (bf16-scale-only) ran Triton on an
                    # fp16-scale checkpoint without anyone noticing.
                    from vllm.logger import init_logger

                    init_logger("vllm.strix").warning_once(
                        "moe_w4a16 falls back to Triton: "
                        + ", ".join(name for name in _CHECKS if name in bad)
                        + f" (group={group}, w1={w1.dtype}, "
                        + f"scales={None if s1 is None else s1.dtype}/"
                        + f"{None if s2 is None else s2.dtype})"
                    )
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
            num_tokens, top_k = hidden_states.size(0), topk_ids.size(1)
            n, k = w1.size(1), w2.size(1)
            slots = num_tokens * top_k
            sorted_ids = expert_ids = num_post = None
            if route != _W4_DECODE:  # the decode kernel routes from topk_ids
                sorted_ids, expert_ids, num_post = moe_align_block_size(
                    topk_ids, bm, w1.size(0)
                )
            cache2 = _resize_cache(workspace13, (slots, n // 2))
            if route == _W4A8 and _moe._can_atomic_out(
                hidden_states, w1, w2, s1, s2, cache2, output, bm, bn
            ):
                torch.ops.strix.moe_wna16_run(
                    cache2,
                    output,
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
                    gsize,
                    activation.value,
                    apply_router_weight_on_input,
                    True,
                )
                return
            cache3 = _resize_cache(workspace2, (slots, k))
            moe_ctx = npu_moe.active()
            if (
                moe_ctx is not None
                and route in (_W4A8, strix._C.MOE_WNA16_W4A16)
                and activation in _FUSED
            ):
                act_kind = 1 if activation == MoEActivation.GELU_TANH else 0
                weights_f32 = (
                    None
                    if apply_router_weight_on_input
                    else topk_weights.reshape(-1).to(torch.float32)
                )
                had128 = self._strix_hadamard128
                lut16 = self._strix_lut16
                x_h128 = None
                cache2_npu = cache2
                if had128:
                    x_h128 = torch.empty_like(hidden_states)
                    torch.ops.strix.hadamard128(hidden_states, x_h128)
                    # Keep NPU scatter buffer disjoint from GPU's in-place
                    # hadamard128(cache2, cache2) by slicing the unused second
                    # half of workspace13 (which is sized >= slots * n).
                    c2_elems = slots * (n // 2)
                    flat_w13 = workspace13.reshape(-1)
                    if flat_w13.numel() >= 2 * c2_elems:
                        cache2_npu = flat_w13[c2_elems : 2 * c2_elems].view(slots, n // 2)
                    else:
                        cache2_npu = torch.empty_like(cache2)

                def _run_gpu(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_wna16_run(
                        cache2,
                        cache3,
                        x_h128 if had128 else hidden_states,
                        w1,
                        w2,
                        s1,
                        s2,
                        s_ids,
                        e_ids,
                        n_p,
                        topk_weights,
                        topk_ids,
                        route,
                        bm,
                        bn,
                        gsize,
                        activation.value,
                        apply_router_weight_on_input,
                        False,
                        had128,
                        lut16,
                        False,
                        had128,
                    )

                def _run_w2(s_ids, e_ids, n_p):
                    torch.ops.strix.moe_wna16_run(
                        cache2_npu,
                        cache3,
                        hidden_states,
                        w1,
                        w2,
                        s1,
                        s2,
                        s_ids,
                        e_ids,
                        n_p,
                        topk_weights,
                        topk_ids,
                        route,
                        bm,
                        bn,
                        gsize,
                        activation.value,
                        apply_router_weight_on_input,
                        False,
                        had128,
                        lut16,
                        True,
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
                    act_kind,
                    cache2_npu,
                    _run_gpu,
                    _run_w2,
                    x_h128=x_h128,
                ):
                    self.moe_sum(
                        cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
                    )
                    return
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
                gsize,
                activation.value,
                apply_router_weight_on_input,
                False,
                self._strix_hadamard128,
                self._strix_lut16,
            )
            self.moe_sum(
                cache3.view(num_tokens, top_k, k), output, topk_ids, expert_map
            )

    return StrixTritonWNA16Experts


# The gates of the two routes, for bench/ and tests/ (moe_wna16_plan calls the
# same ops).
_w4a8_ok = torch.ops.strix.moe_w4a8_ok
_w4_decode_ok = torch.ops.strix.moe_w4_decode_ok


def _act_quant_i8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The w4a8 route's activation quantization (moe_wna16_run does it in
    C++), for bench/arch/moe.py."""
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    sa = torch.empty(
        (x.size(0), x.size(1) // 128), dtype=torch.float32, device=x.device
    )
    torch.ops.strix.moe_act_quant_i8(x, q, sa)
    return q, sa


# Imported last: strix_vllm.moe imports this module for its re-exports.
from strix_vllm import moe as _moe  # noqa: E402,F401
