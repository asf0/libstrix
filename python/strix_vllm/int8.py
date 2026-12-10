# SPDX-License-Identifier: GPL-3.0-only
"""W8A8 int8 linears (compressed-tensors int-quantized) on gfx1151.

vLLM's ROCm fallback is `TritonInt8LinearKernel`: per-channel int8
weights and dynamic per-token int8 activations. Checkpoints store the weights
as signed int8 [N, K]; `strix::w8a8_wmma_gemm` reads the same rows as
excess-128 bytes, so the only repack is a byte flip, done in place at load
(`strix::w8a8_prep`). w8a8_decode (architecture-gated, strix_vllm.ARCH_GATED)
also keeps a bf16 copy of the scales and re-lays the rows for the W8A16
kernels. The per-forward routing, the repack and every threshold live in
csrc/dispatch/linear_w8a8.cpp (`strix::linear_w8a8`, `w8a8_row_bounds`,
`w8a8_prep`), with the measurements behind them; this file keeps the vLLM
kernel class and the Parameter surgery.
"""

import strix  # loads _C.so: torch.ops.strix.linear_w8a8 and strix._C
import torch

from strix_vllm import disabled, fp16_activations_ok, model_gate

_registered = False

# The C++ constants (csrc/dispatch/linear_w8a8.cpp owns the values): _GROUP_K
# for the load-time check, the rest and the two op aliases for the tests.
_GROUP_K = strix._C.W8A8_GROUP_K
_STREAM_MAX_ROWS = strix._C.W8A8_STREAM_MAX_ROWS
_SHORT_K = strix._C.W8A8_SHORT_K
_STREAM_MAX_ROWS_SHORT_K = strix._C.W8A8_STREAM_MAX_ROWS_SHORT_K
_apply_impl = torch.ops.strix.linear_w8a8
_pad_rows = torch.ops.strix.w8a8_pad_rows


def _has_decode_ops() -> bool:
    try:
        torch.ops.strix.w8a16_skinny_gemm  # noqa: B018
        torch.ops.strix.w8a16_stream_gemm  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


def _kernel_class():
    from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel

    class StrixW8A8LinearKernel(TritonInt8LinearKernel):
        """vLLM's int8 scaled-MM contract, with the GEMM on iu8 WMMA."""

        _strix = True  # False: the layer runs on the Triton parent
        # w8a8_decode on for the model being loaded (class-wide, set at the
        # first layer); then each layer's _strix_w_s16 holds its scales in the
        # activation dtype.
        _decode_on: bool | None = None
        _cu_count = 0

        @classmethod
        def can_implement(cls, c) -> tuple[bool, str | None]:
            if c.is_static_input_scheme:
                return False, "strix W8A8 takes dynamic per-token activations"
            if not c.is_channelwise:
                return False, "strix W8A8 takes per-channel weight scales"
            if not c.input_symmetric:
                return False, "strix W8A8 takes symmetric activations"
            # The config carries no weight shape, so K % 128 is checked when
            # the weights arrive (process_weights_after_loading).
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            w = layer.weight
            # w8a8_wmma_gemm needs K % 128 == 0; other layers stay on vLLM's
            # Triton int8 kernel (the parent), weights untouched.
            self._strix = w.size(1) % _GROUP_K == 0
            if not self._strix:
                super().process_weights_after_loading(layer)
                return
            # Decided at the first layer, while vLLM's config names the model.
            if self._decode_on is None:
                self.__class__._decode_on = (
                    model_gate("w8a8_decode")
                    and fp16_activations_ok("w8a8_decode")
                    and _has_decode_ops()
                )
            s = layer.weight_scale
            dtype = getattr(layer, "params_dtype", torch.bfloat16)
            # In place: signed int8 -> excess-128 bytes (shared storage); the
            # fp32 [N] scales; with w8a8_decode, rows off the 1 KiB stride and
            # the scales in the activation dtype (strix::w8a8_prep).
            w_q, w_s, w_s16 = torch.ops.strix.w8a8_prep(
                w.data, s.data, bool(self._decode_on), dtype
            )
            if w.dtype != torch.uint8:
                layer.weight = torch.nn.Parameter(w_q, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(w_s, requires_grad=False)
            layer._strix_w_s16 = None
            if w_s16 is not None:
                from vllm.utils.platform_utils import num_compute_units

                layer.weight = torch.nn.Parameter(w_q, requires_grad=False)
                layer._strix_w_s16 = w_s16
                # Read once here: apply_weights is traced by torch.compile.
                self._cu_count = num_compute_units()

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if not self._strix:
                return super().apply_weights(layer, x, bias)
            w_q, w_s = layer.weight, layer.weight_scale
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.strix.linear_w8a8(
                x_2d,
                w_q,
                w_s,
                bias if bias is None else bias.contiguous(),
                getattr(layer, "_strix_w_s16", None),
                self._cu_count,
            )
            return out.reshape(*x.shape[:-1], w_q.size(0))

    StrixW8A8LinearKernel.__name__ = "StrixW8A8LinearKernel"
    return StrixW8A8LinearKernel


def register() -> None:
    """Put the kernel at the front of ROCm's int8 candidates (idempotent)."""
    global _registered
    if _registered or disabled("w8a8"):
        return
    _registered = True
    from vllm.model_executor.kernels.linear import _POSSIBLE_INT8_KERNELS
    from vllm.platforms import PlatformEnum

    _POSSIBLE_INT8_KERNELS.setdefault(PlatformEnum.ROCM, []).insert(0, _kernel_class())
