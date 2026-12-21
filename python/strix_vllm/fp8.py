# SPDX-License-Identifier: GPL-3.0-only
"""Block-scaled FP8 (float8_e4m3fn, 128x128 scales) and per-channel FP8 W8A16
linears on gfx1151: the vLLM kernel classes and the registration.

The routing (skinny kernel per measured shape, WMMA tiles, dequantize +
hipBLASLt), the per-shape table and the load-time layout of the weight and
scale are C++ (csrc/dispatch/linear_fp8.cpp, torch.ops.strix.linear_fp8,
fp8_skinny_cfg, fp8_prep_block, fp8_prep_channel; linear_fp8_choose names the
kernel a call runs). The activations stay bf16: vLLM's own path quantizes them
to fp8 and runs a Triton block-scaled GEMM with no tuned config for this GPU
(0.6 tok/s decode on the Qwen3.8-27B FP8). Per-output-channel checkpoints
(compressed-tensors "channel" weights with dynamic per-token activations:
Sage-A1.5, MiniCPM-V-4.7, gemma-4 FP8-dynamic) take the same op with an fp32
[N] scale; vLLM's choice there is the FP8 _scaled_mm kernel list, so
StrixFp8ChannelMMKernel goes first in that one.
"""

import strix  # loads _C.so: torch.ops.strix.linear_fp8 and strix._C
import torch

from strix_vllm import disabled, fp16_activations_ok

_C = strix._C

# The C++ constants can_implement checks: the block of block-scaled weights,
# and the K granularity of the per-channel path (BK = 64 tiles; the scale is
# not blocked along K).
_BLOCK = _C.FP8_BLOCK
_CH_K = _C.FP8_CH_K

# STRIX_DISABLE=fp8_raw keeps the bf16-staging WMMA op for the fp16-activation
# kernels, as do models whose activations leave the fp16 range
# (strix_vllm.FP16_ACT_UNSAFE, gemma-4); read at register() and passed to the
# op. fp8_skinny_gemm no longer needs it: a bf16 activation is staged and
# dotted as bf16 there (linear_fp8.cpp, skinny_gate).
_RAW = [True]

# The op and its policy decision (the same C++ the op calls).
_apply_impl = torch.ops.strix.linear_fp8
skinny_cfg = torch.ops.strix.fp8_skinny_cfg


def skinny_max_rows(n: int, k: int, block: bool, raw: bool) -> int:
    """Rows up to which skinny_cfg picks the skinny kernel (profiler labels);
    `raw` is skinny_cfg's fp16-activation gate, which linear_fp8 opens for
    bf16 activations on its own."""
    r = 0
    while r < 16 and skinny_cfg(r + 1, n, k, block, raw) is not None:
        r += 1
    return r


def register() -> None:
    if disabled("fp8"):
        return
    _RAW[0] = not disabled("fp8_raw")
    import vllm.model_executor.kernels.linear as linear_kernels
    from vllm.model_executor.kernels.linear.fp8.block_base import (
        Fp8BlockLinearKernel,
    )
    from vllm.model_executor.kernels.linear.fp8.base import Fp8LinearLayerConfig
    from vllm.model_executor.utils import replace_parameter
    from vllm.platforms import PlatformEnum

    class StrixFp8BlockScaledMMKernel(Fp8BlockLinearKernel):
        # W8A16: the activations stay bf16, so base apply_weights' dynamic
        # per-group activation quantize is skipped.
        apply_input_quant = False

        @classmethod
        def is_supported(cls, compute_capability=None):
            from vllm.platforms.rocm import on_gfx1151

            if not on_gfx1151():
                return False, "strix FP8 W8A16 is built for gfx1151"
            return True, None

        @classmethod
        def can_implement(cls, config: Fp8LinearLayerConfig):
            ok, why = super().can_implement(config)
            if not ok:
                return ok, why
            if tuple(config.weight_quant_key.scale.group_shape) != (_BLOCK, _BLOCK):
                return False, "needs 128x128 weight blocks"
            if config.out_dtype != torch.bfloat16:
                return False, f"needs bf16 activations, got {config.out_dtype}"
            if config.weight_shape[-1] % _BLOCK:
                return False, f"K={config.weight_shape[-1]} must be a multiple of 128"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            params = self._get_layer_params(layer)
            w, bs = params.weight, params.block_scale
            if w.dtype != torch.float8_e4m3fn:
                raise RuntimeError(f"strix FP8 takes float8_e4m3fn, got {w.dtype}")
            w, bs = torch.ops.strix.fp8_prep_block(w, bs)
            replace_parameter(layer, params.WEIGHT, w)
            replace_parameter(layer, params.block_scale_attr, bs)
            from vllm.utils.platform_utils import num_compute_units

            # Read once here: apply_weights is traced by torch.compile.
            self._cu_count = num_compute_units()
            self._raw = _RAW[0] and fp16_activations_ok("fp8_raw")

        def apply_weights(self, layer, x, bias=None, **kwargs):
            params = self._get_layer_params(layer)
            w = params.weight
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.strix.linear_fp8(
                x_2d, w, params.block_scale, bias, self._cu_count, self._raw
            )
            return out.reshape(*x.shape[:-1], w.size(0))

        def apply_block_scaled_mm(self, A, B, As, Bs):
            raise NotImplementedError("strix FP8 overrides apply_weights")

    kernels = linear_kernels._POSSIBLE_FP8_BLOCK_KERNELS[PlatformEnum.ROCM]
    if StrixFp8BlockScaledMMKernel not in kernels:
        kernels.insert(0, StrixFp8BlockScaledMMKernel)

    if disabled("fp8_channel"):
        return
    from vllm.model_executor.kernels.linear.fp8.base import Fp8LinearKernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    class StrixFp8ChannelMMKernel(Fp8LinearKernel):
        """W8A16 for per-channel FP8 weights: the per-token activation
        quantization the checkpoint asks for is skipped (bf16 in)."""

        @classmethod
        def is_supported(cls, compute_capability=None):
            from vllm.platforms.rocm import on_gfx1151

            if not on_gfx1151():
                return False, "strix FP8 W8A16 is built for gfx1151"
            return True, None

        @classmethod
        def can_implement(cls, config: Fp8LinearLayerConfig):
            wkey = config.weight_quant_key
            if wkey.dtype != torch.float8_e4m3fn:
                return False, f"needs float8_e4m3fn weights, got {wkey.dtype}"
            if tuple(wkey.scale.group_shape) != tuple(GroupShape.PER_CHANNEL):
                return False, "needs per-channel weight scales"
            if config.out_dtype not in (None, torch.bfloat16):
                return False, f"needs bf16 activations, got {config.out_dtype}"
            if config.weight_shape[-1] % _CH_K:
                return False, f"K={config.weight_shape[-1]} must be a multiple of {_CH_K}"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            w_name, s_name, _, _ = self.layer_param_names
            w, s = getattr(layer, w_name), getattr(layer, s_name)
            if w.dtype != torch.float8_e4m3fn:
                raise RuntimeError(f"strix FP8 takes float8_e4m3fn, got {w.dtype}")
            w, s = torch.ops.strix.fp8_prep_channel(w, s, self.config.weight_shape[0])
            replace_parameter(layer, w_name, w)
            replace_parameter(layer, s_name, s)
            from vllm.utils.platform_utils import num_compute_units

            self._cu_count = num_compute_units()
            self._raw = _RAW[0] and fp16_activations_ok("fp8_raw")

        def apply_weights(self, layer, x, bias=None, **kwargs):
            w_name, s_name, _, _ = self.layer_param_names
            w, s = getattr(layer, w_name), getattr(layer, s_name)
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.strix.linear_fp8(x_2d, w, s, bias, self._cu_count, self._raw)
            return out.reshape(*x.shape[:-1], w.size(0))

        def apply_scaled_mm(self, **kwargs):
            raise NotImplementedError("strix FP8 overrides apply_weights")

    kernels = linear_kernels._POSSIBLE_FP8_KERNELS[PlatformEnum.ROCM]
    if StrixFp8ChannelMMKernel not in kernels:
        kernels.insert(0, StrixFp8ChannelMMKernel)
