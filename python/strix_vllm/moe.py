# SPDX-License-Identifier: GPL-3.0-only
"""Unquantized MoE on gfx1151.

moe_pad: expert weights get a padded row pitch. Packed rows of 2048 / 512 bf16
are 4 KiB / 1 KiB apart, so the rows a GEMM tile reads together camp on the
same DRAM channels (1.2-1.45x on Triton's fused_moe at prefill sizes). vLLM's
own VLLM_ROCM_MOE_PADDING copies the padded view back into the packed
storage (#46009), which undoes it; here each layer's experts are copied into
padded storage after loading, before vLLM sets up the kernel (and before
CUDA graphs capture the address). Padding at create_weights instead made
LFM2.5's real checkpoint load take 15+ GB more host memory.

moe_gemm: both expert GEMMs run torch.ops.strix.moe_gemm_bf16 (at bandwidth
up to ~1k tokens, ~30 TFLOPS at prefill sizes), with the gate nonlinearity
(SiLU, or GELU-tanh for gemma-4's `gelu_pytorch_tanh`) fused into the w13
epilogue; configurations it does not cover stay on vLLM's TritonExperts.

moe_gemm_relu2 (architecture-gated): Cascade's non-gated ReLU² BF16 experts
use the full-width grouped WMMA path at every batch size. The direct
`moe_decode` mode `"bf16"` path is available only with
`STRIX_ENABLE=moe_bf16_decode`; grouped WMMA is faster at the measured decode
shapes.

moe_w4a16: the same two GEMMs for compressed-tensors int4 experts
(torch.ops.strix.moe_gemm_w4a16). The quantized MoE method and its experts
class are not CustomOps, so register() rebinds the module global that vLLM's
WNA16 oracle resolves (`int_wna16.TritonWNA16Experts`); only the TRITON
backend (symmetric uint4, group 32/64/128, bf16 scales, no zero point) is
hooked.

moe_w8a8_decode: compressed-tensors int8 W8A8 experts (Qwen3.6-35B-A3B-INT8-W8A8)
at decode sizes, <= 16 tokens: torch.ops.strix.moe_w8a8_decode streams each
touched expert once for all of its tokens with the checkpoint's own arithmetic
(int8 activations per token, exact int32 sums, per-channel scales), the
silu-and-mul fused into w13. Each kernel quantizes its input rows itself with
vLLM's per_token_quant_int8 rule (the experts class defers the prepare step's
quantization), so stock's two quantize launches go. Larger batches stay on
vLLM's Triton int8 path, prefill batches take moe_w8a8_prefill.

moe_fp8_decode: the same routing for FP8 experts whose two GEMMs both run raw
(torch.ops.strix.moe_decode mode "fp8_raw"), in moe_gemm_fp8_raw's arithmetic
(exact fp16 weights, scale on fp32 partial sums), at 1-8 tokens
(STRIX_MOE_FP8_DECODE_MAX_TOKENS). bf16 experts and bf16-staged FP8 GEMMs
measured slower on it than on the GEMM paths and stay there.

moe_w4a16_decode (architecture-gated): the same routing for int4 WNA16 experts
at the Qwen3.8-Flash-Next and Qwen4-35B-A3B shapes, group 128 (moe_decode
mode "w4"): exact (q - 8) bf16 weights, fp32 dot2 sums per 32-k slice, the
group scale on the slice sum, up to 16 tokens at the Flash-Next shapes and
128 at the Qwen4-35B-A3B ones (the kernel table's rows; MTP verify at 8
sequences is 24 tokens), capped by STRIX_MOE_W4_DECODE_MAX_TOKENS; larger
batches and other groups keep moe_gemm_w4a16.

moe_w4a8 (prefill, architecture-gated): int8 activations per (row, 128-group)
on the iu8 WMMA (moe_gemm_w4a8), group-128 weights only.

Layout: the expert classes live in `moe_bf16`, `moe_wna16`, `moe_int8` and
`moe_fp8`; the shared tile policies, floor, pads and decode checks are C++
ops (csrc/dispatch/moe_common.h, torch.ops.strix.moe_*), which the family
modules call directly. This module keeps the Python glue (`_pad_rows`'s
Parameter surgery, `_run_decode`'s vLLM workspaces and moe_sum,
`register()`), the old names of the shared helpers as aliases of those ops,
and re-exports every name the family modules define. The family modules
look up the names defined here through this module at call time, so
rebinding `moe.<name>` (tests) changes what their code calls; the C++ ops are
overridden at the dispatcher instead
(bench/model/hot_candidates/_override.py).
"""

import strix  # loads _C.so: torch.ops.strix.moe_* and strix._C
import torch

from strix_vllm import disabled

# The shared tile policies and their tables, the measured floor, the
# import-time environment snapshot, the expert-row pads and the decode
# routes' checks and kernel calls are C++ (csrc/dispatch/moe_common.h, which
# keeps the measurements behind each number): torch.ops.strix.moe_* ops. The
# family modules call those ops; a hot-A/B candidate overrides one at the
# dispatcher (bench/model/hot_candidates/_override.py; the policies take no
# tensor, so key CompositeExplicitAutograd). The names below keep the old
# Python API for bench/ and tests/.

ROW_PAD = strix._C.MOE_ROW_PAD  # elements of pitch added to bf16 expert rows
FP8_ROW_PAD = strix._C.MOE_FP8_ROW_PAD  # bytes added to fp8 / int8 expert rows

# STRIX_MOE_* read now, at import, each with its old parse (moe_common.h).
(
    _BM64_ROWS,
    _W4A8_MIN_TOKENS,
    _W4_DECODE_MAX_TOKENS,
    _W8A8_DECODE_MAX_TOKENS,
    _W8A8_PREFILL_MIN_TOKENS,
    _FP8_DECODE_MAX_TOKENS,
) = torch.ops.strix.moe_init()

# moe_gemm_w8a8's tiles (moe_int8's prefill route).
_W8A8_TILES = ((64, 64), (64, 128), (128, 128))
# register() ran: its OOT method class and the oracles' selectors are installed
# once (register_oot() rejects a duplicate name).
_registered = False


def strix_blocks(num_tokens: int) -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_strix_blocks(num_tokens))


def rows_blocks(num_tokens: int, top_k: int, num_experts: int) -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_rows_blocks(num_tokens, top_k, num_experts))


def bf16_blocks(num_tokens: int, top_k: int, num_experts: int) -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_bf16_blocks(num_tokens, top_k, num_experts))


def fp8_raw_blocks(num_tokens: int, n: int = 0, k: int = 0) -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_fp8_raw_blocks(num_tokens, n, k))


def fp8_blocks(num_tokens: int) -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_fp8_blocks(num_tokens))


def wna16_blocks(num_tokens: int, n: int, k: int) -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_wna16_blocks(num_tokens, n, k))


def w4a8_blocks() -> tuple[int, int]:
    return tuple(torch.ops.strix.moe_w4a8_blocks())


strix_moe_ok = torch.ops.strix.moe_min_rows_ok
_w8a8_decode_geometry = torch.ops.strix.moe_w8a8_decode_geometry
_decode_aligned = torch.ops.strix.moe_decode_aligned


def _mxfp8_scales_ok(weight_scale) -> bool:
    """Whether every e8m0 scale is in [105, 134], where the MXFP8 WMMA GEMMs
    (`mxfp8_moe_wmma`, `inkling_moe_gemm`, `raon_moe_mxfp8_wmma`) apply them to
    fp16 weights exactly (checked once, then cached on the tensor)."""
    ok = getattr(weight_scale, "_strix_wmma_scales_ok", None)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            # The check syncs the host; a capture cannot, and a verdict reached
            # here would cache a graph-time read on the weight. This capture
            # keeps the kernels that do not need it.
            return False
        s = weight_scale.view(torch.uint8)
        ok = bool((s.min() >= 105).item() and (s.max() <= 134).item())
        weight_scale._strix_wmma_scales_ok = ok
    return ok


def _pad_rows(layer: torch.nn.Module, name: str) -> None:
    old = getattr(layer, name)
    new = torch.nn.Parameter(torch.ops.strix.moe_pad_rows(old), requires_grad=False)
    for attr, value in vars(old).items():
        setattr(new, attr, value)
    layer.register_parameter(name, new)
    # The freed packed tensor stays in the caching allocator, and the next
    # layer's (larger) padded tensor cannot reuse it: without this the cache
    # grows by one layer's experts per layer (13+ GB of host RAM on 35B).
    del old
    torch.cuda.empty_cache()


def _run_decode(
    experts,
    output,
    x,
    w1,
    w2,
    s1,
    s2,
    topk_weights,
    topk_ids,
    activation,
    workspace13,
    workspace2,
    apply_router_weight_on_input,
    mode: str,
):
    """Both expert GEMMs on moe_decode (torch.ops.strix.moe_decode_pair, <= 16
    tokens, mode "fp8_raw" or "w4") into vLLM's workspaces, then vLLM's
    moe_sum."""
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    tokens, top_k = topk_ids.shape
    n, k = w1.size(1), w2.size(1)
    slots = tokens * top_k
    cache2 = _resize_cache(workspace13, (slots, n // 2))
    cache3 = _resize_cache(workspace2, (slots, k))
    torch.ops.strix.moe_decode_pair(
        cache2,
        cache3,
        x,
        w1,
        w2,
        s1,
        s2,
        topk_weights,
        topk_ids,
        activation.value,
        apply_router_weight_on_input,
        mode,
    )
    experts.moe_sum(cache3.view(tokens, top_k, k), output, topk_ids, None)


def register() -> None:
    global _registered
    if _registered:
        return
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    # Set before the swaps below: register_oot() asserts its name is new, and the
    # oracles are rebound in place, so a second pass would either raise or
    # nest the selectors.
    _registered = True

    pad = not disabled("moe_pad")
    gemm = not disabled("moe_gemm")
    w4a16 = not disabled("moe_w4a16")
    if pad or gemm:
        experts_cls = _make_experts_cls() if gemm else None

        @UnquantizedFusedMoEMethod.register_oot
        class StrixUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
            def __init__(self, moe):
                super().__init__(moe)
                if experts_cls is not None and self.experts_cls is TritonExperts:
                    self.experts_cls = experts_cls

            def process_weights_after_loading(self, layer) -> None:
                if pad and not self.moe.moe_parallel_config.enable_eplb:
                    _pad_rows(layer, "w13_weight")
                    _pad_rows(layer, "w2_weight")
                super().process_weights_after_loading(layer)

    if w4a16:
        from vllm.model_executor.layers.fused_moe.oracle import int_wna16

        cls = _make_wna16_experts_cls()
        int_wna16.TritonWNA16Experts = cls
        # A future upstream change that imports the class inside the selector
        # instead of reading the module global would silently bypass this.
        assert int_wna16.TritonWNA16Experts is cls

    if not disabled("moe_fp8"):
        from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle

        fp8_cls = _make_fp8_experts_cls(
            raw=not disabled("moe_fp8_raw"), decode=not disabled("moe_fp8_decode")
        )
        fp8_orig = fp8_oracle.backend_to_kernel_cls

        def _fp8_backend_to_kernel_cls(backend, _orig=fp8_orig, _cls=fp8_cls):
            if backend == fp8_oracle.Fp8MoeBackend.TRITON:
                return [_cls]
            return _orig(backend)

        # fp8.py imports TritonExperts inside the selector too, so the global to
        # rebind is the selector itself.
        fp8_oracle.backend_to_kernel_cls = _fp8_backend_to_kernel_cls
        assert fp8_oracle.backend_to_kernel_cls is _fp8_backend_to_kernel_cls

        # The expert rows are padded once, as the weights are converted to the
        # runtime format: by StrixFp8Experts.prepare_fp8_weights where
        # convert_to_fp8_moe_kernel_format takes the experts class (upstream
        # #70295). Older forks take `fp8_backend` first and have no hook, so
        # the function is wrapped there. Callers import it by name, so the
        # modules that already hold it are rebound too.
        import inspect
        import sys

        convert_orig = fp8_oracle.convert_to_fp8_moe_kernel_format
        params = inspect.signature(convert_orig).parameters
        if next(iter(params), None) == "fp8_backend":

            def _convert(*args, _orig=convert_orig, **kwargs):
                w13, w2, w13_scale, w2_scale = _orig(*args, **kwargs)
                backend = kwargs.get("fp8_backend", args[0] if args else None)
                if backend == fp8_oracle.Fp8MoeBackend.TRITON:
                    w13 = torch.ops.strix.moe_pad_fp8_rows(w13)
                    w2 = torch.ops.strix.moe_pad_fp8_rows(w2)
                return w13, w2, w13_scale, w2_scale

            # __dict__, not getattr: a module-level __getattr__
            # (torch.utils.mkldnn builds its ScriptModules there, warning on
            # Python 3.14) must not run.
            for mod in list(sys.modules.values()):
                namespace = getattr(mod, "__dict__", None) or {}
                if namespace.get("convert_to_fp8_moe_kernel_format") is convert_orig:
                    mod.convert_to_fp8_moe_kernel_format = _convert
        else:
            # The hook path: fail loudly if upstream stops consulting it.
            assert "prepare_fp8_weights" in inspect.getsource(convert_orig)

    # Decode-sized W8A8 experts (moe_w8a8_decode, <= 16 tokens) and prefill
    # batches (moe_gemm_w8a8 from _W8A8_PREFILL_MIN_TOKENS), on unless
    # disabled; other batches stay on Triton's int8 path.
    int8_decode = not disabled("moe_w8a8_decode") and _W8A8_DECODE_MAX_TOKENS > 0
    int8_prefill = not disabled("moe_w8a8_prefill") and _W8A8_PREFILL_MIN_TOKENS > 0
    if int8_decode or int8_prefill:
        from vllm.model_executor.layers.fused_moe.oracle import int8 as int8_oracle

        cls = _make_int8_experts_cls(decode=int8_decode, prefill=int8_prefill)
        orig = int8_oracle.backend_to_kernel_cls

        def _backend_to_kernel_cls(backend, _orig=orig, _cls=cls):
            from vllm.model_executor.layers.fused_moe.oracle.int8 import (
                Int8MoeBackend,
            )

            if backend == Int8MoeBackend.TRITON:
                return [_cls]
            return _orig(backend)

        # Unlike the WNA16 oracle, int8.py imports TritonExperts inside the
        # selector, so the global to rebind is the selector itself.
        int8_oracle.backend_to_kernel_cls = _backend_to_kernel_cls
        assert int8_oracle.backend_to_kernel_cls is _backend_to_kernel_cls

        # Pad the int8 expert rows once, as the weights are converted to the
        # backend's format (as for FP8 above; STRIX_DISABLE=moe_pad keeps the
        # packed rows). The compressed-tensors method imports the function by
        # name, so it is imported first and every module holding it rebound.
        if not disabled("moe_pad"):
            import importlib
            import sys

            try:
                importlib.import_module(
                    "vllm.model_executor.layers.quantization.compressed_tensors."
                    "compressed_tensors_moe.compressed_tensors_moe_w8a8_int8"
                )
            except ImportError:
                pass
            int8_convert_orig = int8_oracle.convert_to_int8_moe_kernel_format

            def _int8_convert(*args, _orig=int8_convert_orig, **kwargs):
                w13, w2 = _orig(*args, **kwargs)
                backend = kwargs.get("int8_backend", args[0] if args else None)
                if backend == int8_oracle.Int8MoeBackend.TRITON:
                    w13 = torch.ops.strix.moe_pad_int8_rows(w13)
                    w2 = torch.ops.strix.moe_pad_int8_rows(w2)
                return w13, w2

            for mod in list(sys.modules.values()):
                namespace = getattr(mod, "__dict__", None) or {}
                if namespace.get("convert_to_int8_moe_kernel_format") is int8_convert_orig:
                    mod.convert_to_int8_moe_kernel_format = _int8_convert

    if not disabled("moe_mixed_w4w8"):
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (
            CompressedTensorsMoEMethod,
        )

        mixed_orig = CompressedTensorsMoEMethod.get_moe_method

        def _get_moe_method(quant_config, layer, layer_name: str, _orig=mixed_orig):
            m = maybe_mixed_w4w8_moe_method(quant_config, layer, layer_name)
            if m is not None:
                return m
            return _orig(quant_config, layer, layer_name)

        CompressedTensorsMoEMethod.get_moe_method = staticmethod(_get_moe_method)


# The expert families live in their own modules; every name they define stays
# importable (and patchable) here. Imported last: the family modules import this
# module for the helpers above.
from strix_vllm.moe_bf16 import (  # noqa: E402,F401
    _bf16_decode_opt_in,
    _make_experts_cls,
    _relu2_decode_ok,
    _relu2_gate,
)
from strix_vllm.moe_wna16 import (  # noqa: E402,F401
    _make_wna16_experts_cls,
    _w4a8_ok,
    _w4_decode_ok,
    _act_quant_i8,
    _can_atomic_out,
)
from strix_vllm.moe_int8 import (  # noqa: E402,F401
    _make_int8_experts_cls,
)
from strix_vllm.moe_fp8 import (  # noqa: E402,F401
    _make_fp8_experts_cls,
)
from strix_vllm.moe_mixed import (  # noqa: E402,F401
    maybe_mixed_w4w8_moe_method,
)
