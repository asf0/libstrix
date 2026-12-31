# SPDX-License-Identifier: GPL-3.0-only
"""W8A16 (compressed-tensors uint8b128) and W4A16 (uint4b8) linears on gfx1151.

The routing (which strix kernel runs at which row count), its thresholds and
their measurements live in csrc/dispatch/linear_wna16.cpp: the classes here
only hand the weights to vLLM and call torch.ops.strix.linear_w8a16 /
linear_w4a16, which pick the kernel per call. Decode (M <= 5) runs
strix::w8a16_skinny_gemm on the int8 weights, larger M strix::w8a8_wmma_gemm
(or with STRIX_ENABLE=w8a16_stream 9-64 rows strix::w8a16_stream_gemm).
Weights are stored once as uint8 [N, K] (raw byte - 128 is the signed value)
with row strides moved off the 1 KiB-multiple cliff (strix::pack_w8_rows).
Moved from the fork's RDNAHybridW8A16LinearKernel.

W4A16 keeps vLLM's packed int4 buffer: decode and small verify steps run
strix::w4a16_skinny_gemm, from 8 (group 128) or 9 (group 32 / 64) rows to 64
strix::w4a16_stream_gemm, larger M strix::w4a8_wmma_gemm.

The thresholds below are Python copies that tests/ read; _w4_skinny_cfg is
the copy models/inkling2/model.py calls in traced code, and _pack_w8_rows, _apply_impl and
_w4_apply_impl call the ops. tests/test_dispatch_wna16.py checks them against
the C++.
"""

import torch

from strix_vllm import disabled

MAX_SKINNY_BATCH_SIZE = 5
W4_SKINNY_MAX_ROWS = 14
W4_STREAM_MAX_ROWS = 64
W4_STREAM_MIN_N = 2048


def _w4_skinny_cfg(m: int, n: int) -> int:
    """strix::w4_skinny_cfg in Python: models/inkling2/model.py calls it in traced code,
    where an op call on SymInts would not do. See the C++ for the numbers."""
    if m <= 2:
        return 3
    if m == 3:
        return 1
    if m <= 7 and n >= 4096:
        return 2
    return -1


def _pack_w8_rows(unpacked: torch.Tensor) -> torch.Tensor:
    """[N, K] int32 holding 0..255 -> uint8 [N, K], padded row stride."""
    return torch.ops.strix.pack_w8_rows(unpacked)


def pack_skinny_int4(unpacked: torch.Tensor) -> torch.Tensor:
    """[N, K] uint4 in the layout of vLLM's skinny int4 GEMV (ExLlama shuffle,
    gfx1151 row padding). vLLM dropped its pack_skinny_int4 in #52637; this
    composes the two steps it kept."""
    from vllm.model_executor.kernels.linear.mixed_precision import (
        rdna_hybrid_w4a16 as w4,
    )

    return w4._to_skinny_int4(w4.pack_int4_exllama_shuffle(unpacked))


def _apply_impl(x_2d, w_q, w_s, bias, cu_count, group_size):
    return torch.ops.strix.linear_w8a16(x_2d, w_q, w_s, bias, cu_count, group_size)


def _w4_apply_impl(x_2d, w_q, w_s, bias, cu_count, group_size):
    return torch.ops.strix.linear_w4a16(x_2d, w_q, w_s, bias, cu_count, group_size)


def register() -> None:
    use_w8, use_w4 = not disabled("w8a16"), not disabled("w4a16")
    if not (use_w8 or use_w4):
        return
    import vllm.model_executor.kernels.linear as linear_kernels
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearKernel,
        MPLinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        unpack_quantized_values_into_int32,
    )
    from vllm.model_executor.parameter import permute_param_layout_
    from vllm.platforms import PlatformEnum
    from vllm.scalar_type import scalar_types

    class StrixW8A16LinearKernel(MPLinearKernel):
        @classmethod
        def get_min_capability(cls) -> int:
            return 0

        @classmethod
        def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
            if c.weight_type != scalar_types.uint8b128:
                return False, "strix W8A16 takes symmetric uint8b128 weights"
            if c.zero_points:
                return False, "zero points not supported"
            if c.act_type not in (torch.float16, torch.bfloat16):
                return False, "needs fp16/bf16 activations"
            if c.group_size not in (-1, 32, 128):
                return False, f"group_size {c.group_size} not in (-1, 32, 128)"
            k = c.partition_weight_shape[0]
            if k % 128:
                return False, f"K={k} must be a multiple of 128"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            c = self.config
            w_q_raw = getattr(layer, self.w_q_name)
            w_s_raw = getattr(layer, self.w_s_name)
            unpacked = unpack_quantized_values_into_int32(
                w_q_raw.data, c.weight_type, packed_dim=w_q_raw.packed_dim
            )
            if getattr(w_q_raw, "output_dim", 0) != 0:
                unpacked = unpacked.t().contiguous()
            w_q = torch.ops.strix.pack_w8_rows(unpacked)
            if w_s_raw.dim() == 2:
                permute_param_layout_(w_s_raw, input_dim=1, output_dim=0)
            w_s = w_s_raw.data.contiguous()
            if c.group_size == -1:
                # Channelwise scales load as [N, 1]; the skinny op takes [N].
                w_s = w_s.reshape(-1)
            self._transform_param(layer, self.w_q_name, lambda _: w_q)
            self._transform_param(layer, self.w_s_name, lambda _: w_s)
            from vllm.utils.platform_utils import num_compute_units

            # Read once here: apply_weights is traced by torch.compile.
            self._cu_count = num_compute_units()

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            w_q, w_s, _ = self._get_weight_params(layer)
            x_2d = x.reshape(-1, x.shape[-1])
            group_size = 0 if self.config.group_size == -1 else self.config.group_size
            out = torch.ops.strix.linear_w8a16(
                x_2d, w_q, w_s, bias, self._cu_count, group_size
            )
            return out.reshape(*x.shape[:-1], w_q.size(0))

    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
        RDNAHybridW4A16LinearKernel,
    )

    class StrixW4A16LinearKernel(RDNAHybridW4A16LinearKernel):
        """vLLM's RDNA int4 kernel class (same packed weights) with decode
        and verify on strix's W4A16 skinny and stream ops and prefill on the
        W4A8 WMMA op instead of HIP skinny / Triton."""

        @classmethod
        def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
            ok, why = super().can_implement(c)
            if not ok:
                return ok, why
            if c.weight_type != scalar_types.uint4b8 or c.zero_points:
                return False, "strix W4A16 takes symmetric uint4b8 weights"
            if c.group_size not in (-1, 32, 128):
                return False, f"group_size {c.group_size} not in (-1, 32, 128)"
            k = c.partition_weight_shape[0]
            if k % 128:
                if not (
                    c.group_size == 32
                    and c.act_type == torch.bfloat16
                    and k % 64 == 0
                ):
                    return False, "K must be a multiple of 128"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            from vllm.utils.platform_utils import num_compute_units

            # Read once here: apply_weights is traced by torch.compile.
            self._cu_count = num_compute_units()
            # The W4A8 op's fp32 scales (strix::w8a8_scales), built here so that
            # "Model loading took" counts them. Built lazily, 32-element groups
            # reach that op only at 65-128 rows, which neither the profile
            # forward (8192 rows) nor CUDA graphs (<= 32) run: the cache then
            # appeared after the KV cache was sized (3.4 GiB on gemma-4-31B
            # QAT) and took the host under the memory guard.
            w_q, w_s, _ = self._get_weight_params(layer)
            g = self.config.group_size
            if (2 * w_q.size(1)) % 128 == 0:
                torch.ops.strix.w8a8_scales(
                    w_q, w_s, 0 if g == -1 else g, 2 * w_q.size(1), [128, 32]
                )

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            w_q, w_s, _ = self._get_weight_params(layer)
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.strix.linear_w4a16(
                x_2d, w_q, w_s, bias, self._cu_count, self.config.group_size
            )
            return out.reshape(*x.shape[:-1], w_q.size(0))

    ours = [StrixW4A16LinearKernel] * use_w4 + [StrixW8A16LinearKernel] * use_w8
    for cls in ours:
        linear_kernels.register_linear_kernel(cls, PlatformEnum.ROCM, "mp")
    # register_linear_kernel appends; selection takes the first kernel that
    # can implement a layer, so move ours ahead of the in-tree ones.
    rocm = linear_kernels._POSSIBLE_KERNELS[PlatformEnum.ROCM]
    for cls in ours:
        rocm.insert(0, rocm.pop(rocm.index(cls)))
