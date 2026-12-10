# SPDX-License-Identifier: GPL-3.0-only
"""W8A16 (compressed-tensors uint8b128) and W4A16 (uint4b8) linears on gfx1151.

Decode (M <= 5) runs strix::w8a16_skinny_gemm on the int8 weights; larger M
runs strix::w8a8_wmma_gemm (activations quantized per 128-element group
inside the op, native iu8 WMMA), or with STRIX_ENABLE=w8a16_stream 9-64 rows
strix::w8a16_stream_gemm (bf16 activations). 32-element weight groups have no W8 WMMA
kernel, so above 5 rows they decode the weight and run hipBLASLt. Weights
are stored once as uint8 [N, K] (raw byte - 128 is the signed value) with
row strides moved off the 1 KiB-multiple cliff. Moved from the fork's
RDNAHybridW8A16LinearKernel.

W4A16 keeps vLLM's packed int4 buffer: decode and small verify steps run
strix::w4a16_skinny_gemm, from 8 (group 128) or 9 (group 32 / 64) rows to 64
strix::w4a16_stream_gemm (both fp16/bf16 activations), larger M
strix::w4a8_wmma_gemm (int8 activations).
"""

import os
import weakref

import torch

from strix_vllm import disabled

MAX_SKINNY_BATCH_SIZE = 5
W4A16_MIN_M = 128
_W8A8_GROUP_SIZE = 128
# Row strides that are a multiple of this alias in the vector caches on
# gfx11; such rows get one extra cache line.
_WEIGHT_CLIFF_BYTES = 1024
_STRIDE_PAD_BYTES = 128
# fp32 W8A8 scale copies keyed by weight identity; covers every quantized
# linear of a model (Qwen3.8-27B: 400) so none is rebuilt per forward.
_W8A8_PREP_MAX_ENTRIES = 1024
_W8A8_PREP: dict[int, tuple[weakref.ref, torch.Tensor]] = {}


# W4A16: up to this many rows run strix::w4a16_skinny_gemm (bf16/fp16
# activations, every weight byte read once for all rows) on the shapes the
# stream op does not take (W4_STREAM_MIN_ROWS for the others); above it the
# W4A8 WMMA op. The decode step and a speculative verify step (4-8 rows per
# sequence) are a pure weight stream; the WMMA op (16-row tile, a separate
# int8 activation pass) took 209 us there against 141 us for vLLM's skinny
# kernel on the 27B's in_proj_qkv at 8 rows. From 15 rows the WMMA op is
# faster (bench/kernels/w4a16_skinny.py). Against vLLM's wvSplitK_int4_g up
# to 5 rows (the dispatch before this kernel), 27B AWQ INT4 decode 73.2 ->
# 68.9 ms/step.
W4_SKINNY_MAX_ROWS = 14


# W4A16: up to this many rows (a speculative verify step with several
# requests) run strix::w4a16_stream_gemm: bf16/fp16 activations on the WMMA,
# every weight byte read once for all rows, straight into registers. Its
# rows from 15 on ran on the W4A8 WMMA op before, which quantizes the
# activations to int8 per (row, 128-group) in a separate pass and stages the
# weights through LDS (all linears of a 27B AWQ INT4 step, lm_head included, in the
# architecture profiler: 98.1 / 107.0 / 138.5 ms at 16 / 32 / 64 rows against
# 64.3 at 1 row).
W4_STREAM_MAX_ROWS = 64
# ... and from this many rows on (by group size), where its flat cost per
# step passes the skinny op's, which grows with the rows
# (bench/kernels/w4a16_stream.py, W4 linears per step, us, stream / skinny:
# 27B AWQ group 128 at 7 rows 58,124 / 56,805, at 8 58,283 / 58,948, at 14
# 58,582 / 73,518; 31B QAT group 32 at 8 rows 71,240 / 70,584, at 9 71,452 /
# 77,755, at 14 71,719 / 93,059).
# Group 64 has no checkpoint here and takes group 32's.
W4_STREAM_MIN_ROWS = {128: 8, 64: 9, 32: 9}
# The stream op runs N / 128 workgroups of 8 waves, a wave per 16 output
# columns (split-K over up to 4 workgroups when N / 128 fills the WGPs
# unevenly); below this N there are too few waves to keep the weight stream
# busy, and the skinny / W4A8 ops keep those shapes.
W4_STREAM_MIN_N = 2048
_W4_STREAM_ON: bool | None = None


def _w4_stream_ok(
    x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, group_size: int
) -> bool:
    """Whether strix::w4a16_stream_gemm takes this call (rows checked by the
    caller): group 32 / 64 / 128 scales in the activation dtype, contiguous
    along K, K % 256 == 0, N >= W4_STREAM_MIN_N."""
    global _W4_STREAM_ON
    if _W4_STREAM_ON is None:
        _W4_STREAM_ON = not disabled("w4a16_stream") and hasattr(
            torch.ops.strix, "w4a16_stream_gemm"
        )
    if not _W4_STREAM_ON or group_size not in (32, 64, 128):
        return False
    gps = 256 // group_size  # scales per 256-k stage and row
    return (
        w_q.size(0) >= W4_STREAM_MIN_N
        and (2 * w_q.size(1)) % 256 == 0
        and w_s.dtype == x_2d.dtype
        and w_s.dim() == 2
        and w_s.stride(1) == 1
        and w_s.stride(0) % gps == 0
        and w_s.data_ptr() % (2 * gps) == 0
    )


def _w4_skinny_cfg(m: int, n: int) -> int:
    """w4a16_skinny_gemm's tile for M rows (bit 0: one output row per wave
    instead of four, bit 1: 64 KiB activation chunks instead of 32 KiB; -1:
    the op's own choice, which takes one row per wave for small N). From
    bench/kernels/w4a16_skinny.py on the 27B AWQ linears, summed over a
    step (ms): 1 row 52.3 for cfg 3 against 55.9 for -1, 3 rows 53.1 (cfg 1)
    against 55.5, 4-7 rows cfg 2 (54.0-57.1 against 55.6-58.3), from 8 rows
    -1; from 15 rows the W4A8 op wins (76.7 against 78.5)."""
    if m <= 2:
        return 3
    if m == 3:
        return 1
    if m <= 7 and n >= 4096:
        return 2
    return -1


def _pack_w8_rows(unpacked: torch.Tensor) -> torch.Tensor:
    """[N, K] int32 holding 0..255 -> uint8 [N, K], padded row stride."""
    n, k = unpacked.shape
    w_u8 = (unpacked & 0xFF).to(torch.uint8)
    if k % _WEIGHT_CLIFF_BYTES:
        return w_u8.contiguous()
    buf = torch.empty((n, k + _STRIDE_PAD_BYTES), dtype=torch.uint8, device=w_u8.device)
    out = buf[:, :k]
    out.copy_(w_u8)
    return out


def _w8a8_scales(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    group_size: int,
    k: int | None = None,
    groups: tuple[int, ...] = (_W8A8_GROUP_SIZE,),
):
    """fp32 scales for the W8A8 op ([N] per channel, [G, N] grouped), cached.
    The W4A8 op also takes 32-element groups (groups=(128, 32))."""
    n = w_q.size(0)
    k = w_q.size(1) if k is None else k
    if group_size == 0:
        if w_s.numel() != n:
            return None
    elif group_size not in groups or w_s.shape != (n, k // group_size):
        return None
    if k % _W8A8_GROUP_SIZE:
        return None
    entry = _W8A8_PREP.get(id(w_q))
    if entry is not None and entry[0]() is w_q:
        return entry[1]
    s = (
        w_s.reshape(-1).float().contiguous()
        if group_size == 0
        else w_s.float().t().contiguous()
    )
    if len(_W8A8_PREP) >= _W8A8_PREP_MAX_ENTRIES:
        _W8A8_PREP.pop(next(iter(_W8A8_PREP)))
    _W8A8_PREP[id(w_q)] = (weakref.ref(w_q), s)
    return s


# W8A16 rows W8_STREAM_MIN_ROWS..64 (batched decode, speculative verify) on
# strix::w8a16_stream_gemm instead of the W8A8 WMMA op: bf16 activations and
# the exact dequantized weight on the WMMA, every weight byte read once for
# all rows (the W8A8 op quantizes the activations to int8 per (row,
# 128-group) first). Not measured on a model yet, so opt-in:
# STRIX_ENABLE=w8a16_stream; STRIX_W8A16_STREAM_MIN moves the lower bound.
W8_STREAM_MAX_ROWS = 64
_W8_STREAM: dict[str, object] = {"on": None, "min": None}


def _w8_stream_ok(x_2d: torch.Tensor, w_s: torch.Tensor, group_size: int) -> bool:
    """Whether strix::w8a16_stream_gemm takes this W8A16 call: opted in, rows
    in range, bf16 activations and scales, group 128 or per channel."""
    if _W8_STREAM["on"] is None:
        from strix_vllm import _env_names

        on = "w8a16_stream" in _env_names("STRIX_ENABLE") and not disabled("w8a16_stream")
        try:
            torch.ops.strix.w8a16_stream_gemm  # noqa: B018
        except (AttributeError, RuntimeError):
            on = False
        _W8_STREAM["on"] = on
    if not _W8_STREAM["on"]:
        return False
    if _W8_STREAM["min"] is None:
        try:
            _W8_STREAM["min"] = int(os.environ.get("STRIX_W8A16_STREAM_MIN", "") or 9)
        except ValueError:
            _W8_STREAM["min"] = 9
    m = x_2d.size(0)
    return (
        int(_W8_STREAM["min"]) <= m <= W8_STREAM_MAX_ROWS
        and group_size in (0, 128)
        and x_2d.dtype == torch.bfloat16
        and w_s.dtype == torch.bfloat16
    )


def _apply_impl(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    cu_count: int,
    group_size: int,
) -> torch.Tensor:
    if _w8_stream_ok(x_2d, w_s, group_size):
        if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 or x_2d.data_ptr() % 16:
            x_2d = x_2d.contiguous()
        return torch.ops.strix.w8a16_stream_gemm(x_2d, w_q, w_s, bias, group_size, -1)
    if x_2d.size(0) <= MAX_SKINNY_BATCH_SIZE:
        return torch.ops.strix.w8a16_skinny_gemm(
            w_q, x_2d.contiguous(), w_s, bias, cu_count, group_size
        )
    if group_size == 32:
        # w8a8_wmma_gemm folds weight scales per 128-element group only (its
        # 32-element path is the int4 variant's), and no other strix W8 kernel
        # takes 32-element groups: decode the weight once, run hipBLASLt.
        n, k = w_q.shape
        w = w_q.view(n, k // 32, 32).to(x_2d.dtype)
        w.sub_(128).mul_(w_s.to(x_2d.dtype).reshape(n, k // 32, 1))
        out = torch.nn.functional.linear(x_2d, w.reshape(n, k))
        return out if bias is None else out + bias
    s = _w8a8_scales(w_q, w_s, group_size)
    if s is None:
        raise RuntimeError(
            f"strix W8A16: W8A8 path cannot run N={w_q.size(0)} K={w_q.size(1)} "
            f"group_size={group_size}"
        )
    out = torch.ops.strix.w8a8_wmma_gemm(w_q, x_2d.contiguous(), s)
    return out if bias is None else out + bias


def _apply_fake(x_2d, w_q, w_s, bias, cu_count, group_size):
    return x_2d.new_empty((x_2d.size(0), w_q.size(0)))


def _w4_apply_impl(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    cu_count: int,
    group_size: int,
) -> torch.Tensor:
    """Decode and small verify steps run strix's W4A16 skinny kernel, from
    W4_STREAM_MIN_ROWS to 64 rows its W4A16 stream WMMA op, larger M (and
    shapes the stream op does not take, after the skinny op's 14 rows) the
    W4A8 WMMA op (or, at 32-element groups and prefill sizes, the W4A16 WMMA
    op / a decoded copy), all on the same packed buffer."""
    m = x_2d.size(0)
    stream = (
        W4_STREAM_MIN_ROWS.get(group_size, W4_STREAM_MAX_ROWS + 1)
        <= m
        <= W4_STREAM_MAX_ROWS
        and _w4_stream_ok(x_2d, w_q, w_s, group_size)
    )
    if m <= W4_SKINNY_MAX_ROWS and w_s.dtype == x_2d.dtype and not stream:
        if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 or x_2d.data_ptr() % 16:
            x_2d = x_2d.clone(memory_format=torch.contiguous_format)
        return torch.ops.strix.w4a16_skinny_gemm(
            x_2d, w_q, w_s, bias, group_size, _w4_skinny_cfg(m, w_q.size(0))
        )
    if stream:
        if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 or x_2d.data_ptr() % 16:
            x_2d = x_2d.clone(memory_format=torch.contiguous_format)
        return torch.ops.strix.w4a16_stream_gemm(
            x_2d, w_q, w_s, bias, group_size, -1
        )
    if m <= MAX_SKINNY_BATCH_SIZE:
        import vllm._custom_ops as ops

        return ops.wvSplitK_int4_g(w_q, x_2d, w_s, cu_count, group_size, None, bias)
    # 32-element groups at prefill sizes: bf16-dequant WMMA (no per-group
    # folds, bf16 activations) is 1.16-1.24x the W4A8 op from M ~512; W4A8
    # stays ahead for small M and for 128-element groups.
    if group_size == 32 and x_2d.size(0) > W4A16_MIN_M and w_s.dtype == torch.bfloat16:
        # Prefill M: decode the weight once and run hipBLASLt (1.10-1.41x the
        # fused tile from M 1024 on the gemma-31B shapes; same rule as MXFP4).
        from strix_vllm.mxfp4 import use_dequant

        if use_dequant(x_2d.size(0), x_2d.size(1)):
            out = torch.nn.functional.linear(
                x_2d, torch.ops.strix.w4a16_dequant(w_q, w_s, 32)
            )
            return out if bias is None else out + bias
        return torch.ops.strix.w4a16_wmma_gemm(x_2d.contiguous(), w_q, w_s, bias, 32)
    s = _w8a8_scales(
        w_q, w_s, 0 if group_size == -1 else group_size, 2 * w_q.size(1), (128, 32)
    )
    if s is None:
        raise RuntimeError(
            f"strix W4A16: W4A8 path cannot run N={w_q.size(0)} "
            f"K={2 * w_q.size(1)} group_size={group_size}"
        )
    out = torch.ops.strix.w4a8_wmma_gemm(w_q, x_2d.contiguous(), s)
    return out if bias is None else out + bias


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
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="strix_w8a16_apply",
        op_func=_apply_impl,
        mutates_args=[],
        fake_impl=_apply_fake,
    )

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
            w_q = _pack_w8_rows(unpacked)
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
            out = torch.ops.vllm.strix_w8a16_apply(
                x_2d, w_q, w_s, bias, self._cu_count, group_size
            )
            return out.reshape(*x.shape[:-1], w_q.size(0))

    direct_register_custom_op(
        op_name="strix_w4a16_apply",
        op_func=_w4_apply_impl,
        mutates_args=[],
        fake_impl=_apply_fake,
    )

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
            if c.partition_weight_shape[0] % 128:
                return False, "K must be a multiple of 128"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            from vllm.utils.platform_utils import num_compute_units

            # Read once here: apply_weights is traced by torch.compile.
            self._cu_count = num_compute_units()
            # The W4A8 op's fp32 scales (_w8a8_scales), built here so that
            # "Model loading took" counts them. Built lazily, 32-element groups
            # reach that op only at 65-128 rows, which neither the profile
            # forward (8192 rows) nor CUDA graphs (<= 32) run: the cache then
            # appeared after the KV cache was sized (3.4 GiB on gemma-4-31B
            # QAT) and took the host under the memory guard.
            w_q, w_s, _ = self._get_weight_params(layer)
            g = self.config.group_size
            _w8a8_scales(w_q, w_s, 0 if g == -1 else g, 2 * w_q.size(1), (128, 32))

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            w_q, w_s, _ = self._get_weight_params(layer)
            x_2d = x.reshape(-1, x.shape[-1])
            out = torch.ops.vllm.strix_w4a16_apply(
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
