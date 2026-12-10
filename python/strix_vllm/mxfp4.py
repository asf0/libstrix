# SPDX-License-Identifier: GPL-3.0-only
"""Native MXFP4 (e2m1 + e8m0) W4A16 linears on gfx1151.

Quark MXFP4 checkpoints carry `weight` u8 [N, K/2] (two e2m1 values per byte)
and `weight_scale` u8 [N, K/32] (e8m0). vLLM has no native ROCm kernel for
them, so its emulation runs and dequantizes every weight matrix to bf16 on
every forward. This kernel keeps the packed bytes and the e8m0 scales exactly
as loaded and runs `strix::linear_mxfp4`, which picks mxfp4_gemv (M <= 2),
mxfp4_dequant + hipBLASLt (prefill M) or mxfp4_wmma_gemm
(csrc/dispatch/linear_mxfp4.cpp, with the measurements behind the routing).
The activation QDQ of the emulation is deliberately skipped (W4A16). This
file keeps the vLLM kernel class and the Parameter surgery.
"""

import strix  # loads _C.so: torch.ops.strix.linear_mxfp4 and strix._C
import torch

from strix_vllm import disabled

# The C++ policy and op under their old names (tests/test_dispatch_mxfp4.py);
# csrc/dispatch/linear_mxfp4.cpp owns them.
use_dequant = strix._C.mxfp4_use_dequant
_apply_impl = torch.ops.strix.linear_mxfp4


def _model_dtype() -> torch.dtype | None:
    """The model's activation dtype, or None when no config is active yet."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return None if config is None else config.model_config.dtype


def register() -> None:
    if disabled("mxfp4"):
        return
    import vllm.model_executor.kernels.linear as linear_kernels
    from torch.nn.parameter import Parameter
    from vllm.model_executor.kernels.linear.mxfp4.base import (
        MxFp4LinearKernel,
        MxFp4LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
    )
    from vllm.platforms import PlatformEnum

    class StrixMxfp4LinearKernel(MxFp4LinearKernel):
        @classmethod
        def is_supported(
            cls, compute_capability: int | None = None
        ) -> tuple[bool, str | None]:
            # The kernel is bf16 wave32 WMMA tuned for gfx1151; the op itself
            # has no arch guard, so this is the only gate.
            from vllm.platforms.rocm import on_gfx1151

            if not on_gfx1151():
                return False, "strix MXFP4 W4A16 GEMM is built for gfx1151"
            return True, None

        @classmethod
        def can_implement(
            cls, config: MxFp4LinearLayerConfig
        ) -> tuple[bool, str | None]:
            # None is weight-only; kMxfp4Dynamic is what Quark's MXFP4
            # checkpoints declare, and this kernel simply does not quantize
            # the activations (more accurate, and no extra pass over x).
            if config.activation_quant_key not in (None, kMxfp4Dynamic):
                return False, (
                    "strix MXFP4 is weight-only (bf16 activations), got "
                    f"activation_quant_key={config.activation_quant_key}"
                )
            dtype = _model_dtype()
            if dtype is not None and dtype != torch.bfloat16:
                return False, f"needs bf16 activations, model dtype is {dtype}"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            # The packed weights and e8m0 scales are used as they are: the op
            # decodes them in place. The checkpoint's own Parameters (with the
            # loaders vLLM may still consult) are kept; only a plain tensor or
            # a padded view needs wrapping, which shares storage, and the
            # .contiguous() then is a load-time copy, not a per-forward one.
            for name in ("weight", "weight_scale"):
                param = getattr(layer, name)
                if not param.is_contiguous():
                    param = param.contiguous()
                if not isinstance(param, Parameter):
                    setattr(layer, name, Parameter(param, requires_grad=False))
            k = layer.weight.size(1) * 2
            if k % 128:
                raise ValueError(
                    f"strix MXFP4: K={k} must be a multiple of 128 "
                    f"(N={layer.weight.size(0)})"
                )

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            w_q, w_s = layer.weight, layer.weight_scale
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.strix.linear_mxfp4(x_2d, w_q, w_s, bias)
            return out.reshape(*x.shape[:-1], w_q.size(0))

    # Selection takes the first kernel that reports supported.
    linear_kernels._POSSIBLE_MXFP4_KERNELS[PlatformEnum.ROCM].insert(
        0, StrixMxfp4LinearKernel
    )
