# SPDX-License-Identifier: GPL-3.0-only
"""W8A8 int8 linears (compressed-tensors int-quantized) on gfx1151.

vLLM's ROCm fallback is `TritonInt8ScaledMMLinearKernel`: per-channel int8
weights and dynamic per-token int8 activations. Checkpoints store the weights
as signed int8 [N, K]; `strix::w8a8_wmma_gemm` reads the same rows as
excess-128 bytes (it XORs 0x80 at the LDS commit), so the only repack is a
byte flip, done in place - no second copy of a 30+ GiB expert set.

The op quantizes activations to int8 per 128-element group inside the kernel,
which is finer than the reference's one scale per token. The weights and their
per-channel scales are bit-identical to the checkpoint's.

w8a8_decode (architecture-gated, strix_vllm.ARCH_GATED): batches of up to
_SKINNY_MAX_ROWS rows run strix::w8a16_skinny_gemm and up to _STREAM_MAX_ROWS
strix::w8a16_stream_gemm on the same bytes, with bf16 activations (no
activation quantization) and a bf16 copy of the per-channel scales (exact: the
checkpoint stores bf16). The rows are then re-laid with their stride off the
1 KiB multiple (as strix_vllm.linear._pack_w8_rows lays out W8A16 weights),
once at load. Qwen4-35B-A3B W8A8, all 160 quantized dense linears of a decode
step on the engine's weights under a CUDA graph (hot_candidates/w8a8_kbench.py):
1 row 21.0 ms on w8a8_wmma_gemm against 6.6 ms, 4 rows 20.9 / 6.7 ms, 16 rows
(stream) 21.5 / 8.0 ms; error against an fp32 product of the dequantized
weight 0.0016 against 0.0066 (relative Frobenius). The re-laid rows also
speed w8a8_wmma_gemm up: the same 160 linears at 2,048 rows 180.4 -> 173.7 ms,
at 8,192 rows 723.5 -> 702.3 ms, at 64 rows 20.0 -> 10.9 ms.
"""

import torch

from strix_vllm import disabled, model_gate

_registered = False
# w8a8_wmma_gemm quantizes activations per 128-element group: K % 128 == 0.
_GROUP_K = 128
# w8a8_decode: rows strix::w8a16_skinny_gemm takes (its limit), then the rows
# strix::w8a16_stream_gemm takes (batched decode, speculative verify).
# Summed over the 160 linears of a Qwen4-35B-A3B W8A8 step (w8a8_kbench.py,
# us): 12-32 rows stream 8,383-8,867 against 8,631-9,488 for w8a8_wmma_gemm
# (padded rows), 40-64 rows 10,900-11,410 against 10,391-10,853; K = 512
# (shared-expert down) streams at every count up to 64 (14.3 us against
# 30.7 at 64 rows).
_SKINNY_MAX_ROWS = 8
_STREAM_MAX_ROWS = 32
_SHORT_K = 512
_STREAM_MAX_ROWS_SHORT_K = 64
# Row strides that are a multiple of this alias in the vector caches on gfx11
# (strix_vllm.linear._WEIGHT_CLIFF_BYTES); such rows get _STRIDE_PAD_BYTES more.
_WEIGHT_CLIFF_BYTES = 1024
_STRIDE_PAD_BYTES = 128


def _apply_impl(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    w_s16: torch.Tensor | None = None,
    cu_count: int = 0,
) -> torch.Tensor:
    rows = x_2d.size(0)
    stream_max = _STREAM_MAX_ROWS_SHORT_K if w_q.size(1) <= _SHORT_K else _STREAM_MAX_ROWS
    if w_s16 is not None and w_s16.dtype == x_2d.dtype and rows <= stream_max:
        if rows <= _SKINNY_MAX_ROWS:
            return torch.ops.strix.w8a16_skinny_gemm(
                w_q, x_2d.contiguous(), w_s16, bias, cu_count, 0
            )
        if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 or x_2d.data_ptr() % 16:
            x_2d = x_2d.contiguous()
        return torch.ops.strix.w8a16_stream_gemm(x_2d, w_q, w_s16, bias, 0, -1)
    out = torch.ops.strix.w8a8_wmma_gemm(w_q, x_2d.contiguous(), w_s)
    return out if bias is None else out + bias


def _apply_fake(x_2d, w_q, w_s, bias, w_s16=None, cu_count=0):
    return x_2d.new_empty((x_2d.size(0), w_q.size(0)))


def _has_decode_ops() -> bool:
    try:
        torch.ops.strix.w8a16_skinny_gemm  # noqa: B018
        torch.ops.strix.w8a16_stream_gemm  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


def _pad_rows(w: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K] -> the same bytes with the row stride moved off a 1 KiB
    multiple (a view of [N, K + 128]); other strides are returned as they are."""
    n, k = w.shape
    if k % _WEIGHT_CLIFF_BYTES or w.stride(0) != k:
        return w
    buf = torch.empty((n, k + _STRIDE_PAD_BYTES), dtype=w.dtype, device=w.device)
    out = buf[:, :k]
    out.copy_(w)
    return out


def _kernel_class():
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )

    class StrixW8A8LinearKernel(TritonInt8ScaledMMLinearKernel):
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
            if w.dtype != torch.uint8:
                # Signed int8 -> excess-128 bytes, in place (shared storage).
                layer.weight = torch.nn.Parameter(
                    w.data.view(torch.uint8).bitwise_xor_(0x80), requires_grad=False
                )
                w = layer.weight
            s = layer.weight_scale
            if s.dim() > 1:
                s = s.reshape(-1)
            layer.weight_scale = torch.nn.Parameter(
                s.data.float().contiguous(), requires_grad=False
            )
            # Decided at the first layer, while vLLM's config names the model.
            if self._decode_on is None:
                self.__class__._decode_on = model_gate("w8a8_decode") and _has_decode_ops()
            layer._strix_w_s16 = None
            if self._decode_on and w.size(1) % 64 == 0:
                from vllm.utils.platform_utils import num_compute_units

                layer.weight = torch.nn.Parameter(_pad_rows(w.data), requires_grad=False)
                dtype = getattr(layer, "params_dtype", torch.bfloat16)
                if dtype not in (torch.bfloat16, torch.float16):
                    dtype = torch.bfloat16
                layer._strix_w_s16 = layer.weight_scale.data.to(dtype)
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
            out = torch.ops.vllm.strix_w8a8_apply(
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
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="strix_w8a8_apply",
        op_func=_apply_impl,
        mutates_args=[],
        fake_impl=_apply_fake,
    )
    _POSSIBLE_INT8_KERNELS.setdefault(PlatformEnum.ROCM, []).insert(0, _kernel_class())
