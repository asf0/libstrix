# SPDX-License-Identifier: GPL-3.0-only
"""Inkling2 (ROCm port) mixture of experts on gfx1151 (HIP).

`torch.ops.strix.inkling2_moe` (csrc/dispatch/inkling2_moe.cpp) runs routing,
NVFP4/MXFP8 experts, and combine in HIP for every batch `inkling2_moe_choose`
gives a kernel: up to 64 tokens in one launch (`inkling_moe_decode`) or the
decode pieces (`inkling_moe_route`, `inkling_moe_gemv`, `inkling_moe_combine`),
and larger batches via HIP routing + grouped GEMM v2 (`inkling_moe_gemm`) +
combine. Installed over `vllm.models.inkling2.amd.moe.Inkling2MoE.forward`,
delegating back to the saved fork forward (`_FORK_FORWARD`) when disabled or
off-geometry.
"""

from __future__ import annotations

import strix  # noqa: F401  (registers torch.ops.strix)
import torch
from vllm import envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available

from strix_vllm.moe import _mxfp8_scales_ok

# Installed by model._register_moe() before replacing Inkling2MoE.forward.
_FORK_FORWARD = None


def pretile_nvfp4(weight: torch.Tensor, scale: torch.Tensor):
    """NVFP4 bytes `[..., N, K / 2]` and e4m3 scales `[..., N, K / 16]` in the
    pre-tiled layout the kernels read: per 128 weight rows and 64 columns, the
    rows' 32 code bytes (byte j: column 2j low, 2j + 1 high), and their 4
    scale bytes, contiguous (`[N / 128, K / 64, 128, 32 | 4]`)."""
    *lead, n, k_half = weight.shape
    tiled = weight.reshape(*lead, n // 128, 128, k_half // 32, 32).transpose(-3, -2)
    s8 = scale.view(torch.uint8)
    tiled_s = s8.reshape(*lead, n // 128, 128, k_half // 32, 4).transpose(-3, -2)
    return (
        tiled.reshape(weight.shape),
        tiled_s.reshape(scale.shape).view(scale.dtype),
    )


def _pretile_experts(experts) -> None:
    """Rewrite the experts' NVFP4 weights and block scales in the pre-tiled
    layout, in place, one expert at a time (first forward: the profile run)."""
    if getattr(experts, "_strix_pretiled_nvfp4", False):
        return
    if torch.cuda.is_current_stream_capturing():
        # The rewrite is a load-time transform, not part of a step: captured,
        # it would re-copy the experts on every replay of the graph.
        return
    for name in ("w13", "w2"):
        weight = getattr(experts, f"{name}_weight")
        scale = getattr(experts, f"{name}_weight_scale")
        assert weight.shape[-2] % 128 == 0 and weight.shape[-1] % 32 == 0
        for e in range(weight.shape[0]):
            w, sc = pretile_nvfp4(weight[e], scale[e])
            weight[e].copy_(w)
            scale[e].view(torch.uint8).copy_(sc.view(torch.uint8))
    experts._strix_pretiled_nvfp4 = True


# Zeroed int32 workspace of the HIP kernels' counters, one per device (they
# leave it zeroed; one stream at a time uses it).
_HIP_WORKSPACE: dict[torch.device, torch.Tensor] = {}
HIP_WORKSPACE_INTS = 1024


def hip_workspace(device: torch.device) -> torch.Tensor:
    """The zeroed counters of the HIP kernels on `device`. Allocated inside a
    CUDA graph's capture it stays out of the cache: a graph-private tensor must
    not outlive the capture, and the next replay would read freed memory."""
    ws = _HIP_WORKSPACE.get(device)
    if ws is None:
        ws = torch.zeros(HIP_WORKSPACE_INTS, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _HIP_WORKSPACE[device] = ws
    return ws


def _hip_scales_ok(experts) -> bool:
    """NVFP4, or MXFP8 with every e8m0 scale in 105..134 (the WMMA GEMMs)."""
    return experts.nvfp4 or (
        _mxfp8_scales_ok(experts.w13_weight_scale)
        and _mxfp8_scales_ok(experts.w2_weight_scale)
    )


def hip_path(experts, plan, tokens) -> str:
    """The kernel `torch.ops.strix.inkling2_moe` runs for this batch, or
    "triton" when it takes none (delegates to `_FORK_FORWARD`)."""
    path, _ = torch.ops.strix.inkling2_moe_choose(
        tokens, plan.tile, not experts.nvfp4, _hip_scales_ok(experts)
    )
    return path


def moe_forward_hip(self, x, plan, is_padding):
    """The layer on `torch.ops.strix.inkling2_moe` (routing, experts and
    combine in HIP)."""
    gate, experts = self.gate, self.experts
    if experts.nvfp4:
        _pretile_experts(experts)
        extra = lambda name: (  # noqa: E731
            getattr(experts, f"{name}_weight_amax"),
            getattr(experts, f"{name}_weight_outer_scale_denominator"),
        )
    else:
        extra = lambda name: (None, None)  # noqa: E731
    return torch.ops.strix.inkling2_moe(
        x,
        gate.weight,
        gate.bias,
        experts.expert_bounds,
        experts.counts,
        hip_workspace(x.device),
        is_padding,
        experts.w13_weight,
        experts.w13_weight_scale,
        *extra("w13"),
        experts.w2_weight,
        experts.w2_weight_scale,
        *extra("w2"),
        gate.topk,
        float(gate.route_scale),
        float(experts.gate_cap or 0.0),
        float(experts.up_cap or 0.0),
        plan.tile,
        plan.max_ctas,
        _hip_scales_ok(experts),
    )


def moe_forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
    """`Inkling2MoE.forward` in HIP (`torch.ops.strix.inkling2_moe`), or
    `_FORK_FORWARD` when `hip_path` is `"triton"`."""
    x_c = x.contiguous()
    gate, experts = self.gate, self.experts
    plan = experts.plan(x_c.shape[0])
    is_padding = None
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
    if hip_path(experts, plan, x_c.shape[0]) != "triton":
        out = moe_forward_hip(self, x_c, plan, is_padding)
        return out if experts.ep_size == 1 else tensor_model_parallel_all_reduce(out)
    if _FORK_FORWARD is None:
        raise RuntimeError(
            "inkling2_moe: no HIP path for this batch and fork Inkling2MoE.forward is unavailable"
        )
    return _FORK_FORWARD(self, x, pass_idx)
