# SPDX-License-Identifier: GPL-3.0-only
"""Cascade sigmoid-bias MoE routing on strix::mistral5_sigmoid_routing.

NemotronHMoE configures GroupedTopKRouter with num_expert_group=1, topk_group=1,
scoring_func="sigmoid", renormalize=True, e_score_correction_bias, and
routed_scaling_factor=2.5. With a single group, grouped_topk reduces to
score-space sigmoid-bias top-k routing, which Inductor otherwise lowers into
four Triton kernels (~1.54 ms/step across Cascade-3's 23 MoE layers at b=1).
This hook dispatches that exact geometry to the single wave32 HIP kernel
`strix::mistral5_sigmoid_routing` (~0.11 ms/step across 23 layers).
"""

import torch

from strix_vllm import disabled

_GATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_PAD_DTYPES = (
    torch.bool,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _has_routing_op() -> bool:
    try:
        torch.ops.strix.mistral5_sigmoid_routing  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


def _log_once(msg: str) -> None:
    from vllm.logger import init_logger

    init_logger("vllm.strix_vllm.models.cascade.routing").info_once(msg)


def _wrap_compute_routing(orig):
    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        bias = self.e_score_correction_bias
        if (
            self.scoring_func == "sigmoid"
            and self.num_expert_group == 1
            and self.topk_group == 1
            and self.renormalize
            and self.num_fused_shared_experts == 0
            and router_logits.is_cuda
            and router_logits.dim() == 2
            and router_logits.stride(-1) == 1
            and router_logits.dtype in _GATE_DTYPES
            and 1 <= router_logits.shape[1] <= 512
            and 1 <= self.top_k <= min(16, router_logits.shape[1])
            and (
                bias is None
                or (
                    bias.is_cuda
                    and bias.dim() == 1
                    and bias.shape[0] == router_logits.shape[1]
                    and bias.is_contiguous()
                    and bias.dtype in _GATE_DTYPES
                )
            )
        ):
            t = router_logits.shape[0]
            is_padding = get_moe_padding_mask(t) if self.masks_padding else None
            if is_padding is None or (
                is_padding.is_cuda
                and is_padding.dim() == 1
                and is_padding.shape[0] == t
                and is_padding.is_contiguous()
                and is_padding.dtype in _PAD_DTYPES
            ):
                weights = torch.empty(
                    (t, self.top_k),
                    dtype=torch.float32,
                    device=router_logits.device,
                )
                ids = torch.empty(
                    (t, self.top_k),
                    dtype=torch.int32,
                    device=router_logits.device,
                )
                _log_once("libstrix: Cascade MoE sigmoid routing -> HIP")
                torch.ops.strix.mistral5_sigmoid_routing(
                    weights,
                    ids,
                    router_logits,
                    bias,
                    is_padding,
                    float(self.routed_scaling_factor),
                    1,
                )
                if indices_type is not None and indices_type != torch.int32:
                    ids = ids.to(indices_type)
                return weights, ids
        return orig(
            self,
            hidden_states,
            router_logits,
            indices_type,
            input_ids=input_ids,
        )

    _compute_routing.strix_wrapped = True
    return _compute_routing


def register() -> None:
    if disabled("cascade_routing") or not _has_routing_op():
        return
    try:
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            GroupedTopKRouter,
        )
    except ImportError:
        return
    if not getattr(GroupedTopKRouter._compute_routing, "strix_wrapped", False):
        GroupedTopKRouter._compute_routing = _wrap_compute_routing(
            GroupedTopKRouter._compute_routing
        )
