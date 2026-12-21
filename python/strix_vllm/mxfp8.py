# SPDX-License-Identifier: GPL-3.0-only
"""Native MXFP8 (e4m3 + e8m0) W8A16 linears on gfx1151.

ModelOpt MXFP8 checkpoints (NemoChonk, Mistral Large 5) carry `weight`
float8_e4m3fn [N, K] and `weight_scale` u8 [N, K/32] (e8m0, one byte per 32
weights). No ROCm kernel upstream takes them on gfx1151, so vLLM's emulation
runs and dequantizes every weight matrix to bf16 at load time (1 byte -> 2) or
on every forward. This kernel keeps the e4m3 bytes and the e8m0 scales exactly
as loaded and runs `strix::linear_mxfp8`, which picks mxfp8_gemv (M <= 8),
mxfp8_wmma_gemm (prefill M) or mxfp8_dequant + hipBLASLt
(csrc/dispatch/linear_mxfp8.cpp). The activation QDQ of the emulation is
deliberately skipped (W8A16), like strix_vllm/mxfp4.py.
"""

import strix  # noqa: F401  # loads _C.so: torch.ops.strix.linear_mxfp8
import torch

from strix_vllm import disabled


def _model_dtype() -> torch.dtype | None:
    """The model's activation dtype, or None when no config is active yet."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return None if config is None else config.model_config.dtype


def register() -> None:
    if disabled("mxfp8"):
        return
    import vllm.model_executor.kernels.linear as linear_kernels
    from torch.nn.parameter import Parameter
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearKernel,
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
        kMxfp8Static,
    )
    from vllm.platforms import PlatformEnum

    class StrixMxfp8LinearKernel(Mxfp8LinearKernel):
        # Only the parameters change here (contiguity, Parameter wrapping), so
        # weights exported by the weight cache daemon are used as they are.
        supports_pre_processed_weights = True

        @classmethod
        def executed_activation_key(cls, activation_quant_key):
            # Weight-only: the GEMM stages bf16 activations, the block scales
            # apply to the weights alone.
            return None

        @classmethod
        def _supports_quant_scheme(
            cls, weight_key, activation_key
        ) -> bool:
            return weight_key == kMxfp8Static and activation_key in (
                None,
                kMxfp8Dynamic,
            )

        @classmethod
        def is_supported(
            cls, compute_capability: int | None = None
        ) -> tuple[bool, str | None]:
            # The kernels are bf16 wave32 WMMA/GEMV tuned for gfx1151; the op
            # itself has no arch guard, so this is the only gate.
            from vllm.platforms.rocm import on_gfx1151

            if not on_gfx1151():
                return False, "strix MXFP8 W8A16 GEMM is built for gfx1151"
            return True, None

        @classmethod
        def can_implement(
            cls, config: Mxfp8LinearLayerConfig
        ) -> tuple[bool, str | None]:
            # A batched (BMM) layer has no layout here, and the block-32 scales
            # need K to be a whole number of blocks: linear_mxfp8 itself takes
            # any K % 32 (mxfp8_dequant + hipBLASLt when K % 128 != 0).
            if config.bmm_batch_size is not None:
                return False, "strix MXFP8 does not implement MXFP8 BMM"
            if config.weight_shape[-1] % 32:
                return False, (
                    f"needs K % 32 == 0 (K={config.weight_shape[-1]})"
                )
            dtype = _model_dtype()
            if dtype is not None and dtype != torch.bfloat16:
                return False, f"needs bf16 activations, model dtype is {dtype}"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            # The e4m3 weights and e8m0 scales are used as they are: the op
            # decodes them in place, so there is no load-time bf16 copy. Only a
            # scale tensor wider than [N, K/32] (or a plain tensor instead of a
            # Parameter) needs work, and that is load time, not per forward.
            weight = layer.weight
            assert weight.dtype == torch.float8_e4m3fn, (
                f"strix MXFP8: weight must be float8_e4m3fn, got {weight.dtype}"
            )
            n, k = weight.shape
            assert k % 32 == 0, (
                f"strix MXFP8: K={k} must be a multiple of 32 (N={n})"
            )
            scale = layer.weight_scale
            assert scale.dtype == torch.uint8, (
                f"strix MXFP8: weight_scale must be uint8, got {scale.dtype}"
            )
            scale_k = k // 32
            if tuple(scale.shape) != (n, scale_k):
                scale = scale[:n, :scale_k]
            for name, tensor in (("weight", weight), ("weight_scale", scale)):
                if not tensor.is_contiguous():
                    tensor = tensor.contiguous()
                if not isinstance(tensor, Parameter):
                    tensor = Parameter(tensor, requires_grad=False)
                setattr(layer, name, tensor)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.strix.linear_mxfp8(
                x_2d, layer.weight, layer.weight_scale, bias
            )
            return out.reshape(*x.shape[:-1], layer.weight.size(0))

    # Selection takes the first kernel that reports supported. A second
    # register() in the same process (the plugin loads once per vLLM process,
    # but the entry point may run twice) adds nothing.
    kernels = linear_kernels._POSSIBLE_MXFP8_KERNELS[PlatformEnum.ROCM]
    if not any(k.__name__ == StrixMxfp8LinearKernel.__name__ for k in kernels):
        kernels.insert(0, StrixMxfp8LinearKernel)
