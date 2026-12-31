# SPDX-License-Identifier: GPL-3.0-only
"""Mistral Large 5 (NemoChonk) on gfx1151: the device gates, the Gated
DeltaProduct decode and the routed MXFP4 experts.

`vllm.models.mistral.mistral5.amd` implements ML5 for gfx950 (CDNA4's
native microscaling MFMA): the model's own device check, the sparse MQA
attention backend and `MistralMxfp4TritonExperts` all name it. On gfx1151 the
checkpoint therefore refuses to load (`verify_device`), has no attention
backend (`(9, 5)` only) and cannot build `SparseMQAImpl`, and the experts keep
the Triton path, which quantizes every activation to MXFP8 per step.

This module relaxes the three gates and puts the experts' per-step GEMMs on
`strix::mxfp4_moe_gemv` (`tokens <= 8`, straight from `topk_ids`, no padding)
and `strix::mxfp4_moe_gemm` (vLLM's `moe_align_block_size` layout), with PR
#75400's clamped_relu2 fused into the w1 epilogue
(csrc/moe/mxfp4_moe_gemv.hip, mxfp4_moe_gemm.hip). Any geometry the kernels do
not take falls back to the fork's own `fused_mxfp4_experts`.

`gated_delta_net_decode` likewise runs on `strix::gdp_decode_bf16`
(csrc/gdn/gdp_decode_bf16.hip): one launch per window instead of the U
`fused_recurrent_gated_delta_rule` steps the fork expands each token's
Householder updates into. Windows the kernel does not take keep the Triton
path.

`MistralGDPAttention._gates` runs on `strix::gdp_gates`
(csrc/gdn/gdp_gates.hip): the fp32 log decay and the Householder sigmoid
strengths of one forward in a single launch, where the fork runs a chain of
elementwise ATen kernels over its packed gate logits. Gate logits the kernel
does not take keep the fork's own `_gates`.

`gated_delta_net_prefill` runs on
`strix::gdn_chunk_fwd_k128_v64_c64_bf16`
(csrc/gdn/gdn_chunk_k128_v64_c64_bf16.hip): the wrapper expands each
token's U Householder updates into U consecutive flat steps (the fork's
own `_expand_householder_updates`, the token's log gate on its first step)
and walks them as one 64-token chunked scan with fla's l2 norm of q / k in
kernel, where the fork's Triton kernel chunks the same sequence a window
at a time. `gdp.causal_conv1d_fn` takes the plugin's GDN conv wrapper
(`gdn_conv`) where it fits, so the conv in front of the prefill runs on
`strix::gdn_causal_conv1d` too. Windows either gate rejects keep the
fork's own path.

A trimmed runtime image without `opencv-python-headless` gets a pure-PIL
`transform_image` (mistral_common's Pixtral/NemoChonk image processor), which
otherwise raises `ImportError` in the multimodal dummy profile.

The sparse indexer's FP8 MQA logits likewise run on `strix::fp8_mqa_logits`
(csrc/attn/fp8_mqa_logits.hip) when the fork's `rocm_fp8_mqa_logits` hands
them a block-flat e4m3 K cache with per-key fp32 scales: the tiled HIP kernel
computes the DeepGEMM `fp8_mqa_logits` contract (masked -inf plus the
weighted head sum of relu'd, scaled scores) in one launch, where the fork
falls back to `fp8_mqa_logits_torch` off gfx950.

The selected window's decode then runs on `strix::sparse_mqa_fp8`
(csrc/attn/sparse_mqa_fp8.hip): one WMMA launch over the block-selected rows
of the flat fp8_ds_mla cache (a second merge launch when the fork's own CU
split heuristic splits a token's selection), where the fork's Triton kernel
walks the same window a step at a time. Windows the kernel does not take (an
attention sink, another dtype or shape) keep the Triton path.

`STRIX_DISABLE=mistral5` keeps the fork's gfx950-only path;
`STRIX_DISABLE=mxfp4_moe` keeps its Triton experts,
`STRIX_DISABLE=gdp_decode` its Triton decode window,
`STRIX_DISABLE=gdp_prefill` its Triton prefill,
`STRIX_DISABLE=gdp_gates` its own gate arithmetic,
`STRIX_DISABLE=gdn_conv` its causal conv,
`STRIX_DISABLE=fp8_mqa_logits` its `rocm_fp8_mqa_logits` (AITER or the
PyTorch fallback) and `STRIX_DISABLE=sparse_mqa_fp8` its
`triton_sparse_mqa_fp8_fwd`, with the device gates still relaxed so the
model loads and runs.
"""

import torch

from strix_vllm import disabled

NAME = "mistral5"
EXPERTS_NAME = "mxfp4_moe"
MQA_LOGITS_NAME = "fp8_mqa_logits"
SPARSE_MQA_NAME = "sparse_mqa_fp8"

AMD = "vllm.models.mistral.mistral5.amd"
SPARSE_MQA = f"{AMD}.sparse_mqa"
ROUTED_EXPERTS = f"{AMD}.mxfp4_routed_experts"

# gfx1151's capability tuple: the sparse MQA backend accepts gfx950's (9, 5).
GFX1151 = (11, 5)

# Block sizes the routed-expert kernels read: kBlock in mxfp4_moe_gemv.hip
# (both GEMMs' K describe a block-32 scale) and the GEMM's kBK main-loop step
# with its 16-column N tile. mxfp4_moe_gemv takes up to 32 tokens, and beats
# mxfp4_moe_gemm all the way to T=32 (4.47 ms vs 5.39 ms on NemoChonk shapes).
GEMV_K = 32
GEMV_MAX_TOKENS = 32
GEMM_K = 64
GEMM_N = 16

_logged: set[str] = set()


def _log_once(key: str, what: str, reason: str) -> None:
    """Say once, per key, why a shape kept the fork's Triton path."""
    if key in _logged:
        return
    _logged.add(key)
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info("libstrix: %s (%s)", what, reason)


def _log(reason: str) -> None:
    """Say once why a shape kept the fork's Triton experts."""
    _log_once(f"experts {reason}", "ML5 experts on the Triton path", reason)


def _log_decode(reason: str) -> None:
    """Say once why a decode window kept the fork's Triton path."""
    _log_once(f"decode {reason}", "ML5 GDP decode on the fork's Triton path", reason)


def _has_ops() -> bool:
    try:
        torch.ops.strix.mxfp4_moe_gemv  # noqa: B018
        torch.ops.strix.mxfp4_moe_gemm  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_fp8_mqa_op() -> bool:
    try:
        torch.ops.strix.fp8_mqa_logits  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_paged_mqa_op() -> bool:
    try:
        torch.ops.strix.fp8_paged_mqa_logits  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_conv_update_op() -> bool:
    try:
        torch.ops.strix.causal_conv1d_update_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_sparse_mqa_op() -> bool:
    try:
        torch.ops.strix.sparse_mqa_fp8  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


# Compute units per CUDA device index, for the split heuristic only: the
# probe is cached so a decode step never queries the device it runs on.
_cu_counts: dict[int, int] = {}


def _num_cus(device: torch.device) -> int:
    """The device's CU count, from torch's device properties or vLLM's own
    probe where torch cannot answer."""
    idx = device.index
    if idx not in _cu_counts:
        try:
            count = torch.cuda.get_device_properties(device).multi_processor_count
        except (AttributeError, RuntimeError):
            from vllm.utils.platform_utils import num_compute_units

            count = num_compute_units(idx if idx is not None else 0)
        _cu_counts[idx] = count
    return _cu_counts[idx]


# -- the multimodal processor without OpenCV ----------------------------------


def _patch_mistral_image() -> None:
    """`transform_image` needs OpenCV, which the trimmed runtime image omits.

    `mistral_common.tokens.tokenizers.image.ImageEncoder` (the Pixtral /
    NemoChonk processor) resizes with `cv2.resize(..., INTER_CUBIC)` and so
    raises `ImportError: opencv is not installed` while the multimodal dummy
    profile runs. A pure-PIL BICUBIC resize keeps the same (width, height) ->
    normalized (C, H, W) contract, so only a missing cv2 is replaced: a real
    install keeps its own `transform_image`.
    """
    from mistral_common.imports import is_opencv_installed
    from mistral_common.tokens.tokenizers import image as processor

    orig = processor.transform_image
    if getattr(orig, "_strix", False) or is_opencv_installed():
        return

    def transform_image(image, new_size):
        import numpy as np
        from PIL import Image

        np_image = np.array(
            processor._convert_to_rgb(image).resize(
                new_size, Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        return processor.normalize(
            np_image, processor.DATASET_MEAN, processor.DATASET_STD
        )

    transform_image._strix = True  # type: ignore[attr-defined]
    processor.transform_image = transform_image


# -- device gates -------------------------------------------------------------


def _patch_verify_device() -> None:
    """`amd.verify_device()` raises off gfx950; accept gfx1151 too."""
    from vllm.models.mistral.mistral5 import amd

    orig = amd.verify_device
    if getattr(orig, "_strix", False):
        return

    def verify_device() -> None:
        from vllm.platforms.rocm import on_gfx1151

        if on_gfx1151():
            return
        orig()

    verify_device._strix = True  # type: ignore[attr-defined]
    amd.verify_device = verify_device


# -- sparse MQA ---------------------------------------------------------------


def _patch_sparse_mqa_backend() -> None:
    """The backend claims gfx950's capability `(9, 5)` only."""
    from vllm.models.mistral.mistral5.amd import sparse_mqa

    backend = sparse_mqa.MistralSparseMQABackend
    orig = backend.supports_compute_capability
    if not getattr(orig, "_strix", False):

        def supports_compute_capability(cls, capability) -> bool:
            from vllm.platforms import current_platform

            if current_platform.is_rocm() and (capability.major, capability.minor) == (
                GFX1151
            ):
                return True
            return orig(capability)

        supports_compute_capability._strix = True  # type: ignore[attr-defined]
        backend.supports_compute_capability = classmethod(supports_compute_capability)

    if not disabled("sparse_mqa_draft_meta"):
        builder = getattr(sparse_mqa, "SparseMQAMetadataBuilder", None)
        if builder is not None and not getattr(builder, "_strix_draft_meta", False):
            builder.supports_draft_decode_metadata_update = True
            builder.update_draft_decode_metadata = lambda self, _metadata: None
            builder._strix_draft_meta = True


def _patch_sparse_mqa_impl() -> None:
    """`SparseMQAImpl.__init__` refuses to build off gfx950.

    Its kernels are Triton (sparse_mqa_triton.py) and need nothing gfx950 has,
    so the gate is the device check alone: make `vllm.platforms.rocm.on_gfx950`
    answer True for the duration of the constructor and restore it in
    `finally`, which leaves no state behind.
    """
    from vllm.models.mistral.mistral5.amd import sparse_mqa
    from vllm.platforms import rocm

    impl = sparse_mqa.SparseMQAImpl
    orig_init = impl.__init__
    if getattr(orig_init, "_strix", False):
        return

    def __init__(self, *args, **kwargs) -> None:
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            orig_init(self, *args, **kwargs)
            return
        orig = rocm.on_gfx950
        rocm.on_gfx950 = lambda: True
        try:
            orig_init(self, *args, **kwargs)
        finally:
            rocm.on_gfx950 = orig

    __init__._strix = True  # type: ignore[attr-defined]
    impl.__init__ = __init__


def _wrap_sparse_mqa_fp8(orig):
    """`triton_sparse_mqa_fp8_fwd` on `strix::sparse_mqa_fp8`, `orig` otherwise.

    Same contract as the fork's: `(out, max_logits, lse)` with the log-sum-exp
    base-e and +inf on an empty selection. The kernel takes the flat
    fp8_ds_mla cache (uint8 [rows, 1, 528]), bf16 q with head_dim 256 and
    int32 [tokens, 1, topk] selections; the fork's own split heuristic picks
    num_splits from the device's CU count when the caller leaves it None, so
    a decode step stays one fixed launch (CUDA-graph safe, no syncs).
    """

    def triton_sparse_mqa_fp8_fwd(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink=None,
        topk_length=None,
        out=None,
        num_splits=None,
    ):
        from vllm.platforms.rocm import on_gfx1151

        def fallback():
            return orig(
                q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
            )

        if not on_gfx1151() or attn_sink is not None:
            return fallback()
        if not (
            q.is_cuda
            and kv.is_cuda
            and indices.is_cuda
            and kv.device == q.device
            and indices.device == q.device
            and q.dtype == torch.bfloat16
            and kv.dtype == torch.uint8
            and indices.dtype == torch.int32
            and q.ndim == 3
            and kv.ndim == 3
            and indices.ndim == 3
            and q.shape[1] > 0
            and q.shape[-1] == 256
            and kv.shape[1:] == (1, 528)
            and indices.shape[:2] == (q.shape[0], 1)
            and q.stride(-1) == 1
            and q.stride(1) % 8 == 0
            and q.stride(0) % 8 == 0
            and kv.stride(-1) == 1
            and kv.stride(0) >= 528
            and kv.stride(0) % 16 == 0
            and indices.stride(-1) == 1
            and (
                topk_length is None
                or (
                    topk_length.dtype == torch.int32
                    and topk_length.shape == (q.shape[0],)
                    and topk_length.is_contiguous()
                    and topk_length.device == q.device
                )
            )
            and (
                out is None
                or (
                    out.shape == q.shape
                    and out.dtype == q.dtype
                    and out.stride(-1) == 1
                    and out.stride(1) % 8 == 0
                    and out.stride(0) % 8 == 0
                    and out.device == q.device
                )
            )
        ):
            return fallback()
        tokens, heads = q.shape[:2]
        topk = indices.shape[-1]
        if num_splits is None:
            groups = (heads + 15) // 16
            target = min(
                (2 * _num_cus(q.device)) // max(tokens * groups, 1), topk // 128
            )
            splits = max(s for s in (1, 2, 4, 8, 16) if s <= max(target, 1))
        elif num_splits in (1, 2, 4, 8, 16):
            splits = int(num_splits)
        else:
            return fallback()
        if out is None:
            out = torch.empty_like(q)
        max_logits = torch.empty(
            (tokens, heads), dtype=torch.float32, device=q.device
        )
        lse = torch.empty_like(max_logits)
        if not tokens:
            return out, max_logits, lse
        ws_o = ws_ml = None
        if splits > 1:
            ws_o = torch.empty(
                (tokens, heads, splits, 256), dtype=torch.float32, device=q.device
            )
            ws_ml = torch.empty(
                (tokens, heads, splits, 2), dtype=torch.float32, device=q.device
            )
        torch.ops.strix.sparse_mqa_fp8(
            out,
            max_logits,
            lse,
            q,
            kv,
            indices,
            topk_length,
            float(sm_scale),
            int(splits),
            ws_o,
            ws_ml,
        )
        return out, max_logits, lse

    triton_sparse_mqa_fp8_fwd._strix = True  # type: ignore[attr-defined]
    return triton_sparse_mqa_fp8_fwd


def _patch_sparse_mqa_kernel() -> None:
    """The sparse MQA decode window on `strix::sparse_mqa_fp8` when it fits.

    `sparse_mqa.py` binds `triton_sparse_mqa_fp8_fwd` by name at import (the
    backend keeps it as `self.kernel`), so patching `sparse_mqa_triton` alone
    leaves the fork's function installed where it is called from: both module
    attributes take the wrapper, and a second `register()` that finds
    `sparse_mqa_triton` already wrapped re-points `sparse_mqa`'s own name at
    the wrapper instead of wrapping it twice.
    """
    from vllm.models.mistral.mistral5.amd import sparse_mqa, sparse_mqa_triton

    orig = getattr(sparse_mqa_triton, "triton_sparse_mqa_fp8_fwd", None)
    if orig is None or disabled(SPARSE_MQA_NAME) or not _has_sparse_mqa_op():
        return
    if getattr(orig, "_strix", False):
        sparse_mqa.triton_sparse_mqa_fp8_fwd = orig
        return
    wrapped = _wrap_sparse_mqa_fp8(orig)
    sparse_mqa_triton.triton_sparse_mqa_fp8_fwd = wrapped
    sparse_mqa.triton_sparse_mqa_fp8_fwd = wrapped


def _patch_sparse_indexer() -> None:
    """Register and route the FP8 sparse indexer ops on gfx1151.

    `rocm_aiter_ops.register_ops_once()` registers
    `rocm_aiter_sparse_attn_indexer` only with AITER present or on gfx950, so a
    gfx1151 host has no `torch.ops.vllm.rocm_aiter_sparse_attn_indexer` and the
    patched `forward_hip` below would raise `AttributeError`. Register it here
    instead, keyed off `hasattr` so a second `register()` is a no-op: the op's
    cache insert, MQA logits and top-k fallbacks are local Triton/C++ kernels.

    The two device gates then go: `SparseAttnIndexer.forward_hip` gates that op
    on `on_gfx950()`, and `rocm_fp8_paged_mqa_logits` gates its NORMAL-layout
    Triton kernel (`rocm_fp8_paged_mqa_logits_triton`) on `_ON_GFX950 or
    _ON_GFX942`.
    """
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import _encode_layer_name, direct_register_custom_op
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    if not hasattr(torch.ops.vllm, "rocm_aiter_sparse_attn_indexer"):
        direct_register_custom_op(
            op_name="rocm_aiter_sparse_attn_indexer",
            op_func=rocm_aiter_mla_sparse.rocm_aiter_sparse_attn_indexer,
            mutates_args=["topk_indices_buffer", "candidate_blocks"],
            fake_impl=rocm_aiter_mla_sparse.rocm_aiter_sparse_attn_indexer_fake,
            dispatch_key=current_platform.dispatch_key,
        )

    orig_hip = SparseAttnIndexer.forward_hip
    if not getattr(orig_hip, "_strix", False):

        def forward_hip(self, hidden_states, q_quant, k, weights):
            from vllm.platforms.rocm import on_gfx1151

            if not on_gfx1151():
                return orig_hip(self, hidden_states, q_quant, k, weights)
            assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
            assert isinstance(q_quant, torch.Tensor), (
                "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
            )
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
                compress_ratio=self.compress_ratio,
                candidate_blocks=self.candidate_blocks,
                candidate_block_size=self.candidate_block_size,
                candidate_write=self.candidate_write,
                use_pcp=self.use_pcp,
                pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                cache_layout=self.cache_layout,
                dcp_rank=self.dcp_rank,
                dcp_world_size=self.dcp_world_size,
                cp_interleave=self._parallel_config.cp_kv_cache_interleave_size,
            )

        forward_hip._strix = True  # type: ignore[attr-defined]
        SparseAttnIndexer.forward_hip = forward_hip

    orig_paged = rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits
    if not getattr(orig_paged, "_strix", False):

        def rocm_fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            *,
            compress_ratio=1,
            cache_layout=None,
            dcp_world_size=1,
        ):
            from vllm.platforms.rocm import on_gfx1151

            if (
                on_gfx1151()
                and kv_cache_fp8.shape[1] > 1
                and (
                    cache_layout == "NORMAL"
                    or rocm_aiter_mla_sparse._indexer_k_is_c4a_block_flat(
                        compress_ratio
                    )
                )
            ):
                if kv_cache_fp8.shape[1] % 64 == 0:
                    if (
                        not disabled("fp8_paged_mqa_logits")
                        and _has_paged_mqa_op()
                        and q_fp8.is_cuda
                        and q_fp8.dtype == torch.float8_e4m3fn
                        and q_fp8.dim() == 4
                        and q_fp8.stride(3) == 1
                        and 1 <= q_fp8.shape[2] <= 256
                        and q_fp8.shape[3] > 0
                        and q_fp8.shape[3] % 4 == 0
                        and kv_cache_fp8.dtype in (torch.uint8, torch.float8_e4m3fn)
                        and (
                            kv_cache_fp8.dim() == 3
                            or (
                                kv_cache_fp8.dim() == 4
                                and kv_cache_fp8.size(2) == 1
                            )
                        )
                        and kv_cache_fp8.size(-1) == q_fp8.shape[3] + 4
                        and kv_cache_fp8.stride(-1) == 1
                        and kv_cache_fp8.stride(1) == kv_cache_fp8.size(-1)
                        and (
                            kv_cache_fp8.dim() == 3
                            or kv_cache_fp8.stride(2) == kv_cache_fp8.size(-1)
                        )
                        and kv_cache_fp8.stride(0)
                        >= kv_cache_fp8.size(1) * kv_cache_fp8.size(-1)
                        and kv_cache_fp8.stride(0) % 4 == 0
                        and (
                            torch.compiler.is_compiling()
                            or kv_cache_fp8.data_ptr() % 4 == 0
                        )
                        and weights.dtype == torch.float32
                        and weights.dim() == 2
                        and weights.stride(1) == 1
                        and block_tables.dtype == torch.int32
                        and block_tables.dim() == 2
                        and block_tables.stride(1) == 1
                        and context_lens.dtype == torch.int32
                    ):
                        batch_size, next_n = q_fp8.shape[0], q_fp8.shape[1]
                        cl = context_lens.reshape(-1)
                        if not cl.is_contiguous():
                            cl = cl.contiguous()
                        ctx_per_row = not (next_n > 1 and cl.numel() == batch_size)
                        out_logits = rocm_aiter_mla_sparse._decode_logits_workspace(
                            batch_size * next_n, max_model_len
                        )
                        torch.ops.strix.fp8_paged_mqa_logits(
                            out_logits,
                            q_fp8,
                            kv_cache_fp8,
                            weights,
                            cl,
                            block_tables,
                            int(max_model_len),
                            ctx_per_row,
                        )
                        _log_once(
                            "paged_mqa_hip",
                            "fp8_paged_mqa_logits",
                            "using strix HIP kernel",
                        )
                        return out_logits
                    return rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits_triton(
                        q_fp8,
                        kv_cache_fp8,
                        weights,
                        context_lens,
                        block_tables,
                        max_model_len,
                    )
                return rocm_aiter_mla_sparse.fp8_paged_mqa_logits_torch(
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    context_lens,
                    block_tables,
                    max_model_len,
                )
            return orig_paged(
                q_fp8,
                kv_cache_fp8,
                weights,
                context_lens,
                block_tables,
                schedule_metadata,
                max_model_len,
                compress_ratio=compress_ratio,
                cache_layout=cache_layout,
                dcp_world_size=dcp_world_size,
            )

        rocm_fp8_paged_mqa_logits._strix = True  # type: ignore[attr-defined]
        rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits = rocm_fp8_paged_mqa_logits

    orig_mqa = getattr(rocm_aiter_mla_sparse, "rocm_fp8_mqa_logits", None)
    if (
        orig_mqa is None
        or disabled(MQA_LOGITS_NAME)
        or not _has_fp8_mqa_op()
        or getattr(orig_mqa, "_strix", False)
    ):
        return

    def rocm_fp8_mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
        from vllm.platforms.rocm import on_gfx1151

        if on_gfx1151() and isinstance(kv, tuple) and len(kv) == 2:
            k_fp8, scale = kv
            if (
                q.is_cuda
                and q.dtype == torch.float8_e4m3fn
                and k_fp8.dtype == torch.float8_e4m3fn
                and scale.dtype == torch.float32
                and weights.dtype == torch.float32
                and cu_seqlen_ks.dtype == torch.int32
                and cu_seqlen_ke.dtype == torch.int32
                and q.dim() == 3
                and k_fp8.dim() == 2
                and weights.dim() == 2
                and cu_seqlen_ks.dim() == 1
                and cu_seqlen_ke.dim() == 1
                and q.shape[0]
                == weights.shape[0]
                == cu_seqlen_ks.shape[0]
                == cu_seqlen_ke.shape[0]
                and q.shape[1] == weights.shape[1]
                and q.shape[2] == k_fp8.shape[1]
                and scale.numel() == k_fp8.shape[0]
                and (scale.dim() == 1 or (scale.dim() == 2 and scale.shape[1] == 1))
                and q.shape[1] > 0
                and q.shape[2] > 0
                and q.shape[2] % 8 == 0
                and k_fp8.device == q.device
                and scale.device == q.device
                and weights.device == q.device
                and cu_seqlen_ks.device == q.device
                and cu_seqlen_ke.device == q.device
            ):
                out = torch.empty(
                    (q.shape[0], k_fp8.shape[0]), dtype=torch.float32, device=q.device
                )
                torch.ops.strix.fp8_mqa_logits(
                    out,
                    q.contiguous(),
                    k_fp8.contiguous(),
                    scale.contiguous(),
                    weights.contiguous(),
                    cu_seqlen_ks.contiguous(),
                    cu_seqlen_ke.contiguous(),
                )
                return out
        return orig_mqa(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)

    rocm_fp8_mqa_logits._strix = True  # type: ignore[attr-defined]
    rocm_aiter_mla_sparse.rocm_fp8_mqa_logits = rocm_fp8_mqa_logits


# -- Gated DeltaProduct decode ------------------------------------------------

DECODE_NAME = "gdp_decode"


def _gdp_unsupported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
) -> str | None:
    """Why this window cannot take `gdp_decode_bf16` (None: it can)."""
    if not (
        q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and beta.dtype == torch.float32
        and ssm_state.dtype in (torch.float32, torch.bfloat16)
    ):
        return "dtypes"
    if not (
        q.dim() == 3
        and k.dim() == 4
        and v.dim() == 4
        and g.dim() == 2
        and beta.dim() == 3
        and ssm_state.dim() == 4
    ):
        return "ranks"
    if not (q.size(-1) == 128 and v.size(-1) == 64 and k.size(2) in (1, 2, 3)):
        return f"head dims K {q.size(-1)}, V {v.size(-1)}, U {k.size(2)}"
    if g.size(1) % q.size(1):
        return f"GQA {g.size(1)} v heads over {q.size(1)} k heads"
    if (
        q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or ssm_state.stride(-1) != 1
        or ssm_state.stride(-2) != 128
        or ssm_state.stride(0) % 4
        or ssm_state.stride(1) % 4
    ):
        return "last strides / state slot alignment"
    return None


def _wrap_gdp_decode(orig):
    """`gated_delta_net_decode` on `strix::gdp_decode_bf16`, `orig` otherwise.

    Same contract as the fork's: the window's `[tokens, HV, 64]` outputs and
    every token's state written back into `ssm_state`. The kernel reads `g` and
    `beta` through their strides, so only the index tensors are normalized to
    the int32 layouts it checks.
    """

    def gated_delta_net_decode(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.platforms.rocm import on_gfx1151

        def fallback() -> torch.Tensor:
            return orig(
                q, k, v, g, beta, ssm_state, state_indices, query_start_loc,
                num_accepted_tokens,
            )

        tokens = q.size(0)
        if not on_gfx1151() or not tokens or not state_indices.numel():
            return fallback()
        reason = _gdp_unsupported(q, k, v, g, beta, ssm_state)
        if reason is not None:
            _log_decode(reason)
            return fallback()
        ids = state_indices if state_indices.dim() == 2 else state_indices[:, None]
        ids = ids.to(torch.int32)
        if ids.stride(1) != 1:
            ids = ids.contiguous()
        starts = query_start_loc.to(torch.int32)
        if not starts.is_contiguous():
            starts = starts.contiguous()
        accepted = None
        if num_accepted_tokens is not None:
            accepted = num_accepted_tokens.to(torch.int32)
            if not accepted.is_contiguous():
                accepted = accepted.contiguous()
        # v is [tokens, HV, U, 64]: one 64-wide row per token and v head.
        out = q.new_empty(tokens, g.size(1), 64)
        torch.ops.strix.gdp_decode_bf16(
            out, q, k, v, g, beta, ssm_state, ids, starts, accepted
        )
        return out

    gated_delta_net_decode._strix = True  # type: ignore[attr-defined]
    return gated_delta_net_decode


def _has_gdp_fused_op() -> bool:
    try:
        torch.ops.strix.gdp_decode_fused_gates_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _wrap_gdp_decode_fused(orig):
    from vllm.models.mistral.mistral5.amd import gdp as gdp_mod

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        slots: torch.Tensor,
        starts: torch.Tensor,
        accepted: torch.Tensor | None = None,
        *,
        convolve: bool = True,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151() or not mixed_qkv.size(0) or not slots.numel():
            return orig(
                self,
                mixed_qkv,
                gate_logits,
                slots,
                starts,
                accepted,
                convolve=convolve,
                out=out,
            )
        if convolve:
            conv_state, conv_weight = self._conv_state_and_weight()
            mixed_qkv = gdp_mod.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weight,
                activation="silu",
                conv_state_indices=slots[:, 0],
                num_accepted_tokens=accepted,
                query_start_loc=starts,
                max_query_len=slots.size(1),
                out=torch.empty_like(mixed_qkv),
            )
        q, k, v = self._split_qkv(mixed_qkv)
        ssm_state = self.kv_cache[1]
        a_log = self.A_log
        dt_bias = self.dt_bias
        hv = self.local_v_heads
        u = k.size(2)
        ok = (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and ssm_state.dtype in (torch.float32, torch.bfloat16)
            and q.dim() == 3
            and k.dim() == 4
            and v.dim() == 4
            and ssm_state.dim() == 4
            and q.size(-1) == 128
            and v.size(-1) == 64
            and u in (1, 2, 3)
            and hv % q.size(1) == 0
            and q.stride(-1) == 1
            and k.stride(-1) == 1
            and v.stride(-1) == 1
            and ssm_state.stride(-1) == 1
            and ssm_state.stride(-2) == 128
            and ssm_state.stride(0) % 4 == 0
            and ssm_state.stride(1) % 4 == 0
            and gate_logits.is_cuda
            and gate_logits.dim() == 2
            and gate_logits.size(0) == q.size(0)
            and gate_logits.size(1) == hv + hv * u
            and gate_logits.stride(1) == 1
            and gate_logits.dtype in GATE_DTYPES
            and a_log.is_cuda
            and a_log.is_contiguous()
            and a_log.dtype in GATE_DTYPES
            and dt_bias.is_cuda
            and dt_bias.is_contiguous()
            and dt_bias.dtype in GATE_DTYPES
            and (
                out is None
                or (
                    out.is_cuda
                    and out.dtype == torch.bfloat16
                    and out.shape == (q.size(0), hv, 64)
                    and out.stride(2) == 1
                )
            )
        )
        if not ok:
            return orig(
                self,
                mixed_qkv,
                gate_logits,
                slots,
                starts,
                accepted,
                convolve=False,
                out=out,
            )
        ids = slots if slots.dim() == 2 else slots[:, None]
        if ids.dtype != torch.int32:
            ids = ids.to(torch.int32)
        if ids.stride(1) != 1:
            ids = ids.contiguous()
        st = starts if starts.dtype == torch.int32 else starts.to(torch.int32)
        if not st.is_contiguous():
            st = st.contiguous()
        acc = None
        if accepted is not None:
            acc = accepted if accepted.dtype == torch.int32 else accepted.to(torch.int32)
            if not acc.is_contiguous():
                acc = acc.contiguous()
        dst = out if out is not None else q.new_empty(q.size(0), hv, 64)
        _log_once(
            "gdp_decode_fused",
            "gdp._decode",
            "using fused strix::gdp_decode_fused_gates_bf16 (zero-copy out)",
        )
        torch.ops.strix.gdp_decode_fused_gates_bf16(
            dst,
            q,
            k,
            v,
            gate_logits,
            a_log,
            dt_bias,
            self.decay_lower_bound,
            ssm_state,
            ids,
            st,
            acc,
        )
        return dst

    _decode._strix = True  # type: ignore[attr-defined]
    return _decode


def _patch_gdp_decode() -> None:
    """The GDP decode window on `strix::gdp_decode_bf16` (or fused gates)."""
    if disabled(DECODE_NAME):
        return
    from vllm.models.mistral.mistral5.amd import gdp

    if hasattr(torch.ops.strix, "gdp_decode_bf16"):
        orig = gdp.gated_delta_net_decode
        if not getattr(orig, "_strix", False):
            gdp.gated_delta_net_decode = _wrap_gdp_decode(orig)

    if not disabled(GATES_NAME) and _has_gdp_fused_op():
        cls = gdp.MistralGDPAttention
        orig_dec = cls._decode
        if not getattr(orig_dec, "_strix", False):
            cls._decode = _wrap_gdp_decode_fused(orig_dec)


# -- Gated DeltaProduct prefill ----------------------------------------------

PREFILL_NAME = "gdp_prefill"


def _has_gdp_prefill_op() -> bool:
    try:
        torch.ops.strix.gdn_chunk_fwd_k128_v64_c64_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_gdp_prefill_u2_op() -> bool:
    try:
        torch.ops.strix.gdp_chunk_fwd_u2_k128_v64_c64_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_gdp_prefill_u3_op() -> bool:
    try:
        torch.ops.strix.gdp_chunk_fwd_u3_k128_v64_c48_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _log_prefill(reason: str) -> None:
    """Say once why a prefill window kept the fork's Triton path."""
    _log_once(f"prefill {reason}", "ML5 GDP prefill on the fork's Triton path", reason)


def _prefill_unsupported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> str | None:
    """Why this window cannot take `gdn_chunk_fwd_k128_v64_c64_bf16` (None:
    it can): every TORCH_CHECK of the kernel, checked here so a refused
    shape falls back instead of raising."""
    if not (
        q.is_cuda
        and q.dtype == torch.bfloat16 == k.dtype == v.dtype
        and g.dtype == torch.float32 == beta.dtype
        and initial_state.dtype in (torch.float32, torch.bfloat16)
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.dim() == 1
        and cu_seqlens.numel() >= 2
        and q.device == k.device == v.device == g.device == beta.device
        and initial_state.device == q.device
        and cu_seqlens.device == q.device
    ):
        return "dtypes / devices / cu_seqlens"
    if not (
        q.dim() == 3
        and k.dim() == 4
        and v.dim() == 4
        and g.dim() == 2
        and beta.dim() == 3
        and initial_state.dim() == 4
    ):
        return "ranks"
    if not (
        q.shape[2] == 128
        and k.shape[3] == 128
        and v.shape[3] == 64
        and k.shape[2] == v.shape[2] == beta.shape[2]
        and k.shape[2] >= 1
    ):
        return f"head dims K {q.shape[2]}, V {v.shape[3]}, U {k.shape[2]}"
    hk = q.shape[1]
    hv = v.shape[1]
    if not (
        hk == k.shape[1]
        and hk > 0
        and hv > 0
        and hv == g.shape[1] == beta.shape[1]
        and hv % hk == 0
        and q.shape[0] == k.shape[0] == v.shape[0] == g.shape[0] == beta.shape[0]
    ):
        return f"heads / tokens: {hk} k heads over {hv} v heads"
    if tuple(initial_state.shape) != (cu_seqlens.numel() - 1, hv, 64, 128):
        return f"initial_state {tuple(initial_state.shape)}"
    return None


def _wrap_gdp_prefill(orig):
    """`gated_delta_net_prefill` on `strix::gdn_chunk_fwd_k128_v64_c64_bf16`,
    `orig` otherwise.

    Same contract as the fork's: the window's `[tokens, HV, 64]` outputs and
    the fp32 final state. The U Householder updates of each token become U
    flat steps of one chunked scan (the fork's own expansion), and a token's
    output is the last update's row of the flat result. Everything the
    kernel checks is made true on the way in, so the gate only has to weed
    out the shapes it cannot normalize.
    """

    def gated_delta_net_prefill(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ):
        from vllm.platforms.rocm import on_gfx1151

        def fallback():
            return orig(q, k, v, g, beta, initial_state, cu_seqlens)

        if not on_gfx1151():
            return fallback()
        reason = _prefill_unsupported(q, k, v, g, beta, initial_state, cu_seqlens)
        if reason is not None:
            _log_prefill(reason)
            return fallback()
        tokens, updates, hv = q.shape[0], k.shape[2], v.shape[1]
        if not tokens:
            return q.new_empty(0, hv, 64), initial_state.float()
        if (
            updates == 2
            and not disabled("gdp_prefill_u2")
            and _has_gdp_prefill_u2_op()
        ):
            q_u = (
                q
                if (
                    q.stride(2) == 1
                    and q.stride(0) % 8 == 0
                    and q.stride(1) % 8 == 0
                )
                else q.contiguous()
            )
            k_u = (
                k
                if (
                    k.stride(3) == 1
                    and k.stride(0) % 8 == 0
                    and k.stride(1) % 8 == 0
                    and k.stride(2) % 8 == 0
                )
                else k.contiguous()
            )
            v_u = (
                v
                if (
                    v.stride(3) == 1
                    and v.stride(0) % 8 == 0
                    and v.stride(1) % 8 == 0
                    and v.stride(2) % 8 == 0
                )
                else v.contiguous()
            )
            g_u = g if g.stride(1) == 1 else g.contiguous()
            b_u = (
                beta
                if (beta.stride(2) == 1 and beta.stride(1) == 2)
                else beta.contiguous()
            )
            init_u = initial_state.contiguous()
            cu_u = cu_seqlens.to(torch.int32).contiguous()
            lens = cu_u[1:] - cu_u[:-1]
            chunks = (lens + 31) // 32
            chunk_offsets = torch.empty_like(cu_u)
            chunk_offsets[0] = 0
            chunk_offsets[1:] = chunks.cumsum(0)
            nseq = cu_u.numel() - 1
            max_chunks = (tokens + 31) // 32 + nseq
            o = torch.empty((tokens, hv, 64), dtype=torch.bfloat16, device=q.device)
            final_state = torch.empty_like(init_u)
            a = torch.empty(
                (max_chunks, hv, 64, 64), dtype=torch.bfloat16, device=q.device
            )
            p = torch.empty(
                (max_chunks, hv, 32, 64), dtype=torch.bfloat16, device=q.device
            )
            gc = torch.empty(
                (max_chunks, hv, 32), dtype=torch.float32, device=q.device
            )
            torch.ops.strix.gdp_chunk_fwd_u2_k128_v64_c64_bf16(
                o,
                final_state,
                a,
                p,
                gc,
                q_u,
                k_u,
                v_u,
                g_u,
                b_u,
                init_u,
                cu_u,
                chunk_offsets,
                max_chunks,
                128.0 ** -0.5,
                True,
            )
            return o, final_state.float()
        if (
            updates == 3
            and not disabled("gdp_prefill_u3")
            and _has_gdp_prefill_u3_op()
        ):
            q_u = (
                q
                if (
                    q.stride(2) == 1
                    and q.stride(0) % 8 == 0
                    and q.stride(1) % 8 == 0
                )
                else q.contiguous()
            )
            k_u = (
                k
                if (
                    k.stride(3) == 1
                    and k.stride(0) % 8 == 0
                    and k.stride(1) % 8 == 0
                    and k.stride(2) % 8 == 0
                )
                else k.contiguous()
            )
            v_u = (
                v
                if (
                    v.stride(3) == 1
                    and v.stride(0) % 8 == 0
                    and v.stride(1) % 8 == 0
                    and v.stride(2) % 8 == 0
                )
                else v.contiguous()
            )
            g_u = g if g.stride(1) == 1 else g.contiguous()
            b_u = (
                beta
                if (beta.stride(2) == 1 and beta.stride(1) == 3)
                else beta.contiguous()
            )
            init_u = initial_state.contiguous()
            cu_u = cu_seqlens.to(torch.int32).contiguous()
            lens = cu_u[1:] - cu_u[:-1]
            chunks = (lens + 15) // 16
            chunk_offsets = torch.empty_like(cu_u)
            chunk_offsets[0] = 0
            chunk_offsets[1:] = chunks.cumsum(0)
            nseq = cu_u.numel() - 1
            max_chunks = (tokens + 15) // 16 + nseq
            o = torch.empty((tokens, hv, 64), dtype=torch.bfloat16, device=q.device)
            final_state = torch.empty_like(init_u)
            a = torch.empty(
                (max_chunks, hv, 48, 48), dtype=torch.bfloat16, device=q.device
            )
            p = torch.empty(
                (max_chunks, hv, 16, 48), dtype=torch.bfloat16, device=q.device
            )
            gc = torch.empty(
                (max_chunks, hv, 16), dtype=torch.float32, device=q.device
            )
            torch.ops.strix.gdp_chunk_fwd_u3_k128_v64_c48_bf16(
                o,
                final_state,
                a,
                p,
                gc,
                q_u,
                k_u,
                v_u,
                g_u,
                b_u,
                init_u,
                cu_u,
                chunk_offsets,
                max_chunks,
                128.0 ** -0.5,
                True,
            )
            return o, final_state.float()
        from vllm.models.mistral.mistral5.amd import gdp

        q_e, k_e, v_e, g_e, beta_e = (
            t.squeeze(0).contiguous()
            for t in gdp._expand_householder_updates(q, k, v, g, beta)
        )
        initial_state = initial_state.contiguous()
        # Varlen metadata over the flat step sequence, all on GPU: the kernel
        # never reads it back, so nothing syncs (CUDA-graph safe).
        step_starts = (cu_seqlens * updates).to(torch.int32).contiguous()
        lens = step_starts[1:] - step_starts[:-1]
        chunks = (lens + 63) // 64
        chunk_offsets = torch.empty_like(step_starts)
        chunk_offsets[0] = 0
        chunk_offsets[1:] = chunks.cumsum(0)
        nseq = step_starts.numel() - 1
        t_exp = tokens * updates
        max_chunks = (t_exp + 63) // 64 + nseq
        o = torch.empty((t_exp, hv, 64), dtype=torch.bfloat16, device=q.device)
        final_state = torch.empty_like(initial_state)
        a = torch.empty(
            (max_chunks, hv, 64, 64), dtype=torch.bfloat16, device=q.device
        )
        p = torch.empty_like(a)
        gc = torch.empty(
            (max_chunks, hv, 64), dtype=torch.float32, device=q.device
        )
        torch.ops.strix.gdn_chunk_fwd_k128_v64_c64_bf16(
            o,
            final_state,
            a,
            p,
            gc,
            q_e,
            k_e,
            v_e,
            g_e,
            beta_e,
            initial_state,
            step_starts,
            chunk_offsets,
            max_chunks,
            128.0 ** -0.5,
            True,
        )
        return o[updates - 1 :: updates], final_state.float()

    gated_delta_net_prefill._strix = True  # type: ignore[attr-defined]
    return gated_delta_net_prefill


def _patch_gdp_prefill() -> None:
    """The GDP prefill on `strix::gdn_chunk_fwd_k128_v64_c64_bf16` when it
    fits."""
    if disabled(PREFILL_NAME) or not _has_gdp_prefill_op():
        return
    from vllm.models.mistral.mistral5.amd import gdp

    orig = gdp.gated_delta_net_prefill
    if getattr(orig, "_strix", False):
        return
    gdp.gated_delta_net_prefill = _wrap_gdp_prefill(orig)


def _wrap_gdp_conv_update(orig):
    def causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        conv_state_indices=None,
        num_accepted_tokens=None,
        query_start_loc=None,
        max_query_len=-1,
        null_block_id=0,
        validate_data=False,
        out=None,
        enable_pdl=False,
    ):
        compiling = torch.compiler.is_compiling()
        if isinstance(activation, bool):
            silu = activation
            act_ok = True
        elif activation is None:
            silu = False
            act_ok = True
        else:
            silu = activation in ("silu", "swish")
            act_ok = silu
        width = weight.shape[1] if weight.dim() == 2 else -1
        dim = weight.shape[0] if weight.dim() == 2 else -1
        x_ok = (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() in (2, 3)
            and (x.dim() == 2 or query_start_loc is None)
            and x.size(1) == dim
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and (compiling or x.data_ptr() % 16 == 0)
            and (x.dim() == 2 or x.size(2) == 1 or x.stride(2) % 8 == 0)
        )
        out_ok = out is None or (
            out.is_cuda
            and out.dtype == torch.bfloat16
            and out.shape == x.shape
            and out.stride(1) == 1
            and out.stride(0) % 8 == 0
            and (compiling or out.data_ptr() % 16 == 0)
            and (out.dim() == 2 or out.size(2) == 1 or out.stride(2) % 8 == 0)
        )
        csi_ok = conv_state_indices is None or (
            conv_state_indices.dtype in (torch.int32, torch.int64)
            and conv_state_indices.dim() == 1
        )
        nat_ok = num_accepted_tokens is None or (
            num_accepted_tokens.dtype in (torch.int32, torch.int64)
            and num_accepted_tokens.dim() == 1
        )
        qsl_ok = query_start_loc is None or (
            query_start_loc.dtype in (torch.int32, torch.int64)
            and query_start_loc.dim() == 1
            and conv_state_indices is not None
        )
        supported = (
            act_ok
            and x_ok
            and out_ok
            and 2 <= width <= 4
            and dim % 8 == 0
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and (compiling or weight.data_ptr() % 16 == 0)
            and (
                bias is None
                or (
                    bias.dtype == torch.bfloat16
                    and bias.is_contiguous()
                    and bias.numel() == dim
                )
            )
            and conv_state is not None
            and conv_state.dtype == torch.bfloat16
            and conv_state.dim() == 3
            and conv_state.size(1) == dim
            and conv_state.size(2) >= width - 1
            and csi_ok
            and nat_ok
            and qsl_ok
        )
        if not supported:
            _log_once(
                "gdp_conv_update_fb",
                "gdp.causal_conv1d_update",
                "fallback to Triton (shapes)",
            )
            return orig(
                x,
                conv_state,
                weight,
                bias=bias,
                activation=activation,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc,
                max_query_len=max_query_len,
                null_block_id=null_block_id,
                validate_data=validate_data,
                out=out,
                enable_pdl=enable_pdl,
            )
        csi = conv_state_indices
        if csi is not None and csi.dtype != torch.int32:
            csi = csi.to(torch.int32)
        nat = num_accepted_tokens
        if nat is not None and nat.dtype != torch.int32:
            nat = nat.to(torch.int32)
        qsl = query_start_loc
        if qsl is not None:
            if qsl.dtype != torch.int32:
                qsl = qsl.to(torch.int32)
            if not qsl.is_contiguous():
                qsl = qsl.contiguous()
        dst = x if out is None else out
        has_null = null_block_id is not None
        nbid = 0 if null_block_id is None else int(null_block_id)
        _log_once(
            "gdp_conv_update_hip",
            "gdp.causal_conv1d_update",
            "using strix causal_conv1d_update_bf16",
        )
        torch.ops.strix.causal_conv1d_update_bf16(
            dst, x, weight, bias, conv_state, csi, nat, qsl, nbid, has_null, silu
        )
        return dst

    causal_conv1d_update.strix_wrapped = True  # type: ignore[attr-defined]
    return causal_conv1d_update


def _patch_gdp_conv() -> None:
    """The GDP causal conv on the plugin's GDN conv wrapper where it fits.

    `gdp.causal_conv1d_fn` is the same varlen width-4 conv the Qwen GDN
    layers call, so `strix_vllm.gdn._wrap_conv` takes it too (the wrapper
    falls back to the fork's function off-geometry); `gdp.causal_conv1d_update`
    routes to `strix::causal_conv1d_update_bf16`; `strix_wrapped` keeps a
    second register() from wrapping either twice.
    """
    if disabled("gdn_conv"):
        return
    from vllm.models.mistral.mistral5.amd import gdp

    if not getattr(gdp.causal_conv1d_fn, "strix_wrapped", False):
        from strix_vllm import gdn

        gdp.causal_conv1d_fn = gdn._wrap_conv(gdp.causal_conv1d_fn)

    orig_update = getattr(gdp, "causal_conv1d_update", None)
    if (
        orig_update is not None
        and not getattr(orig_update, "strix_wrapped", False)
        and _has_conv_update_op()
    ):
        gdp.causal_conv1d_update = _wrap_gdp_conv_update(orig_update)


# -- Gated DeltaProduct gates -------------------------------------------------

GATES_NAME = "gdp_gates"
GATE_NAME = "mistral5_gate"
ROUTING_NAME = "mistral5_routing"
_PAD_DTYPES = (
    torch.bool,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)

# The dtypes the kernel reads: the gate logits' and the layer's A_log /
# dt_bias parameters', both converted to fp32 in kernel.
GATE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _has_gdp_gates_op() -> bool:
    try:
        torch.ops.strix.gdp_gates  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _wrap_gdp_gates(orig):
    """`MistralGDPAttention._gates` on `strix::gdp_gates`, `orig` otherwise.

    Same contract as the fork's: the fp32 log decay `[tokens, HV]` and the
    Householder sigmoid strengths `[tokens, HV, H]` of the packed gate logits.
    The kernel reads those logits through their strides, so the wrapper only
    inspects their properties: no copy, and no device or memory query that a
    capture would record, so it is safe under torch.compile and CUDA graphs.
    """

    def _gates(self, gate_logits: torch.Tensor):
        if (
            gate_logits.is_cuda
            and gate_logits.dim() == 2
            and gate_logits.stride(-1) == 1
            and gate_logits.dtype in GATE_DTYPES
            and self.A_log.is_cuda
            and self.A_log.dtype in GATE_DTYPES
            and self.dt_bias.is_cuda
            and self.dt_bias.dtype in GATE_DTYPES
        ):
            return torch.ops.strix.gdp_gates(
                gate_logits,
                self.A_log,
                self.dt_bias,
                self.local_v_heads,
                self.num_householder,
                self.decay_lower_bound,
            )
        return orig(self, gate_logits)

    _gates._strix = True  # type: ignore[attr-defined]
    return _gates


def _patch_gdp_gates() -> None:
    """The GDP gates on `strix::gdp_gates` when the layer's shapes fit."""
    if disabled(GATES_NAME) or not _has_gdp_gates_op():
        return
    from vllm.models.mistral.mistral5.amd import gdp

    cls = gdp.MistralGDPAttention
    orig = cls._gates
    if getattr(orig, "_strix", False):
        return
    cls._gates = _wrap_gdp_gates(orig)


# -- router gate (bf16_gemv_f32) and sigmoid-bias routing ---------------------


def _has_bf16_gemv_f32_op() -> bool:
    try:
        torch.ops.strix.bf16_gemv_f32  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_routing_op() -> bool:
    try:
        torch.ops.strix.mistral5_sigmoid_routing  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_moe_topk_sum_op() -> bool:
    try:
        torch.ops.strix.moe_topk_sum_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_moe_topk_sum_rmsnorm_op() -> bool:
    try:
        torch.ops.strix.moe_topk_sum_rmsnorm_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _apply_rmsnorm_ref(
    x: torch.Tensor, norm_w: torch.Tensor, norm_eps: float
) -> torch.Tensor:
    if x.numel() == 0:
        return x
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
    return (xf * inv * norm_w.float()).to(x.dtype)


_FUSED_MOE_BY_KEY: dict[str, object] = {}


def _ensure_ml5_routed_experts_normed_op() -> None:
    if hasattr(getattr(torch.ops, "strix_vllm", None), "ml5_routed_experts_normed"):
        return

    @torch.library.custom_op(
        "strix_vllm::ml5_routed_experts_normed", mutates_args=()
    )
    def _ml5_routed_experts_normed(
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        norm_w: torch.Tensor,
        layer_key: str,
        clamp_scale: float,
        norm_eps: float,
    ) -> torch.Tensor:
        from vllm.models.mistral.mistral5.amd import mxfp4_routed_experts

        moe = _FUSED_MOE_BY_KEY.get(layer_key)
        if moe is not None:
            experts = moe.experts
        else:
            from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
                get_layer_from_name,
            )

            experts = get_layer_from_name(layer_key)
        topk_weights, topk_ids = experts.router.select_experts(
            hidden_states=routed_input,
            router_logits=router_logits,
            topk_indices_dtype=experts.routed_experts.quant_method.topk_indices_dtype,
        )
        return mxfp4_routed_experts.fused_mxfp4_experts(
            routed_input,
            w1,
            s1,
            w2,
            s2,
            topk_ids,
            topk_weights,
            clamp_scale,
            norm_w=norm_w,
            norm_eps=norm_eps,
        )

    @_ml5_routed_experts_normed.register_fake
    def _ml5_routed_experts_normed_fake(
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        norm_w: torch.Tensor,
        layer_key: str,
        clamp_scale: float,
        norm_eps: float,
    ) -> torch.Tensor:
        return torch.empty_like(routed_input)


def _fused_routed_norm_args(moe, routed_input, router_logits):
    if not (
        isinstance(routed_input, torch.Tensor)
        and isinstance(router_logits, torch.Tensor)
        and not disabled("moe_topk_sum")
        and not disabled(EXPERTS_NAME)
        and _has_ops()
        and _has_moe_topk_sum_rmsnorm_op()
    ):
        return None
    from vllm.models.mistral.mistral5.amd.mxfp4_routed_experts import (
        MistralMxfp4Mxfp8BF16MoEMethod,
    )
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return None
    experts = getattr(moe, "experts", None)
    mc = getattr(experts, "moe_config", None)
    re = getattr(experts, "routed_experts", None)
    norm = getattr(moe, "routed_expert_norm", None)
    if experts is None or mc is None or re is None or norm is None:
        return None
    if not (
        mc.tp_size == 1
        and mc.ep_size == 1
        and mc.dp_size == 1
        and mc.pcp_size == 1
        and not mc.has_bias
    ):
        return None
    clamp = mc.activation_clamped_relu2_limit
    if clamp is None:
        return None
    if routed_input.ndim != 2 or routed_input.shape[-1] != mc.hidden_dim:
        return None
    if not (
        getattr(experts, "gate", None) is None
        and getattr(experts, "_shared_experts", None) is None
        and getattr(experts, "routed_input_transform", None) is None
        and getattr(experts, "routed_output_transform", None) is None
        and getattr(experts, "routed_scaling_factor", 1.0) == 1.0
        and getattr(experts, "zero_expert_type", None) is None
        and getattr(re, "expert_map", None) is None
        and not getattr(re, "apply_router_weight_on_input", False)
        and getattr(re, "routing_sink", None) is None
    ):
        return None
    qm = getattr(re, "quant_method", None)
    if not isinstance(qm, MistralMxfp4Mxfp8BF16MoEMethod):
        return None
    w1 = getattr(re, "w13_weight", None)
    s1 = getattr(re, "w13_weight_scale", None)
    w2 = getattr(re, "w2_weight", None)
    s2 = getattr(re, "w2_weight_scale", None)
    if not all(
        isinstance(t, torch.Tensor)
        and not t.is_meta
        and t.is_cuda
        and t.dtype == torch.uint8
        for t in (w1, s1, w2, s2)
    ):
        return None
    norm_w = getattr(norm, "weight", None)
    if not (
        isinstance(norm_w, torch.Tensor)
        and not norm_w.is_meta
        and norm_w.is_cuda
        and norm_w.is_contiguous()
        and norm_w.ndim == 1
        and norm_w.shape[0] == mc.hidden_dim
        and norm_w.dtype in (torch.bfloat16, torch.float32)
    ):
        return None
    layer_key = getattr(experts, "layer_name", None) or str(id(moe))
    return (
        w1,
        s1,
        w2,
        s2,
        norm_w,
        layer_key,
        float(clamp),
        float(norm.variance_epsilon),
    )


def call_routed_experts_normed(
    moe, routed_input: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    args = _fused_routed_norm_args(moe, routed_input, router_logits)
    if args is None:
        return moe.routed_expert_norm(moe.experts(routed_input, router_logits))
    w1, s1, w2, s2, norm_w, layer_key, clamp_scale, norm_eps = args
    _FUSED_MOE_BY_KEY[layer_key] = moe
    if torch.compiler.is_compiling():
        _ensure_ml5_routed_experts_normed_op()
        return torch.ops.strix_vllm.ml5_routed_experts_normed(
            routed_input,
            router_logits,
            w1,
            s1,
            w2,
            s2,
            norm_w,
            layer_key,
            clamp_scale,
            norm_eps,
        )
    from vllm.models.mistral.mistral5.amd import mxfp4_routed_experts

    topk_weights, topk_ids = moe.experts.router.select_experts(
        hidden_states=routed_input,
        router_logits=router_logits,
        topk_indices_dtype=moe.experts.routed_experts.quant_method.topk_indices_dtype,
    )
    return mxfp4_routed_experts.fused_mxfp4_experts(
        routed_input,
        w1,
        s1,
        w2,
        s2,
        topk_ids,
        topk_weights,
        clamp_scale,
        norm_w=norm_w,
        norm_eps=norm_eps,
    )


def _make_bf16_gate_method():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _StrixBf16GateMethod(UnquantizedLinearMethod):
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            w = getattr(layer, "weight", None)
            if (
                not isinstance(w, torch.Tensor)
                or not w.is_cuda
                or w.dtype != torch.float32
                or w.dim() != 2
            ):
                return
            w_bf16 = w.data.to(torch.bfloat16)
            if not torch.equal(w.data, w_bf16.float()):
                return
            del layer._parameters["weight"]
            layer.register_parameter(
                "weight", torch.nn.Parameter(w_bf16, requires_grad=False)
            )
            layer.allow_cublas_router_gemm = True
            layer._strix_bf16_gate = True
            _log_once(
                "bf16_gate",
                "ML5 router gate kept in bf16 (fp32 accum via bf16_gemv_f32)",
                "exact bf16 weights",
            )

    return _StrixBf16GateMethod()


def _patch_router_gate() -> None:
    if disabled(GATE_NAME) or not _has_bf16_gemv_f32_op():
        return
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.mistral.mistral5.amd import moe

    cls = moe.MistralLatentMoE
    orig_init = cls.__init__
    if not getattr(orig_init, "_strix", False):

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            from vllm.platforms.rocm import on_gfx1151

            gate = getattr(self, "gate", None)
            if (
                on_gfx1151()
                and gate is not None
                and gate.is_unquantized
                and gate.bias is None
                and gate.out_dtype == torch.float32
                and isinstance(gate.quant_method, UnquantizedLinearMethod)
            ):
                gate.quant_method = _make_bf16_gate_method()

        __init__._strix = True  # type: ignore[attr-defined]
        cls.__init__ = __init__

    orig_fwd = GateLinear.forward
    if not getattr(orig_fwd, "_strix", False):

        def forward(self, x: torch.Tensor):
            if (
                getattr(self, "_strix_bf16_gate", False)
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.dim() == 2
                and self.weight.dtype == torch.bfloat16
            ):
                return self._return(torch.ops.strix.bf16_gemv_f32(x, self.weight))
            return orig_fwd(self, x)

        forward._strix = True  # type: ignore[attr-defined]
        GateLinear.forward = forward


def _wrap_sigmoid_routing(orig):
    def sigmoid_bias_routing(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        *,
        router_biases: torch.Tensor | None,
        routed_scale: float,
        bias_space: str,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )
        from vllm.platforms.rocm import on_gfx1151

        if (
            on_gfx1151()
            and renormalize
            and bias_space in ("logit", "score")
            and gating_output.is_cuda
            and gating_output.dim() == 2
            and gating_output.stride(-1) == 1
            and gating_output.dtype in GATE_DTYPES
            and 1 <= gating_output.shape[1] <= 512
            and 1 <= topk <= 16
            and topk <= gating_output.shape[1]
            and (
                router_biases is None
                or (
                    router_biases.is_cuda
                    and router_biases.dim() == 1
                    and router_biases.shape[0] == gating_output.shape[1]
                    and router_biases.is_contiguous()
                    and router_biases.dtype in GATE_DTYPES
                )
            )
        ):
            t = gating_output.shape[0]
            if is_padding is None:
                is_padding = get_moe_padding_mask(t)
            if is_padding is None or (
                is_padding.is_cuda
                and is_padding.dim() == 1
                and is_padding.shape[0] == t
                and is_padding.is_contiguous()
                and is_padding.dtype in _PAD_DTYPES
            ):
                weights = torch.empty(
                    (t, topk), dtype=torch.float32, device=gating_output.device
                )
                ids = torch.empty(
                    (t, topk), dtype=torch.int32, device=gating_output.device
                )
                torch.ops.strix.mistral5_sigmoid_routing(
                    weights,
                    ids,
                    gating_output,
                    router_biases,
                    is_padding,
                    float(routed_scale),
                    0 if bias_space == "logit" else 1,
                )
                return weights, ids
        return orig(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            router_biases=router_biases,
            routed_scale=routed_scale,
            bias_space=bias_space,
            is_padding=is_padding,
        )

    sigmoid_bias_routing._strix = True  # type: ignore[attr-defined]
    return sigmoid_bias_routing


def _patch_sigmoid_routing() -> None:
    if disabled(ROUTING_NAME) or not _has_routing_op():
        return
    from vllm.models.mistral.mistral5.amd import moe

    orig = moe.sigmoid_bias_routing
    if getattr(orig, "_strix", False):
        return
    moe.sigmoid_bias_routing = _wrap_sigmoid_routing(orig)


# -- routed MXFP4 experts -----------------------------------------------------


def _rows_ok(t: torch.Tensor) -> bool:
    """The bf16 activation row layout both kernels check for."""
    return (
        t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.stride(1) == 1
        and t.stride(0) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _weights_ok(w: torch.Tensor, n: int, k: int) -> bool:
    """Packed e2m1 [E, N, K/2] uint8 rows both kernels check for."""
    return (
        w.dtype == torch.uint8
        and w.dim() == 3
        and w.stride(2) == 1
        and w.stride(1) % 16 == 0
        and w.stride(0) % 16 == 0
        and w.size(1) == n
        and w.size(2) * 2 == k
        and w.data_ptr() % 16 == 0
    )


def _unsupported(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> str | None:
    """Why these shapes cannot take the HIP experts (None: they can)."""
    tokens, hidden = x.shape
    intermediate = w1.size(1)
    if not (_rows_ok(x) and _weights_ok(w1, intermediate, hidden)):
        return "activation or w1 layout"
    if not _weights_ok(w2, hidden, intermediate):
        return "w2 layout"
    if tokens <= GEMV_MAX_TOKENS:
        if hidden % GEMV_K or intermediate % GEMV_K:
            return (
                f"GEMV needs K % {GEMV_K} == 0 "
                f"(hidden {hidden}, intermediate {intermediate})"
            )
    elif hidden % GEMM_K or intermediate % GEMM_K or hidden % GEMM_N:
        return (
            f"GEMM needs hidden % {GEMM_K} == 0, intermediate % {GEMM_K} == 0 "
            f"and hidden % {GEMM_N} == 0 (hidden {hidden}, "
            f"intermediate {intermediate})"
        )
    return None


def _wrap_fused(orig):
    """`fused_mxfp4_experts` on the strix kernels, `orig` for other geometries.

    Same contract as the fork's: one TP shard in, `[tokens, hidden]` out, no
    reduction across ranks, and no host sync on the routing (CUDA-graph safe
    across all of its steps, like the kernels' own replays).
    """
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    def fused_mxfp4_experts(
        x: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        clamp_scale: float,
        *,
        norm_w: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ) -> torch.Tensor:
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            out = orig(x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale)
            return (
                _apply_rmsnorm_ref(out, norm_w, norm_eps)
                if norm_w is not None
                else out
            )
        tokens, hidden = x.shape
        if not tokens:
            return torch.empty_like(x)
        if not x.is_contiguous():
            x = x.contiguous()
        reason = _unsupported(x, w1, w2)
        if reason is not None:
            _log(reason)
            out = orig(x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale)
            return (
                _apply_rmsnorm_ref(out, norm_w, norm_eps)
                if norm_w is not None
                else out
            )
        num_experts, intermediate, _ = w1.shape
        topk = topk_ids.shape[1]
        ids = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.contiguous().to(torch.int32)
        )
        clamp = float(clamp_scale)
        if tokens <= GEMV_MAX_TOKENS:
            # mxfp4_moe_gemv already zeroes out-of-range/negative ids slots.
            weights = (
                topk_weights.view(-1)
                if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
                else topk_weights.float().contiguous().view(-1)
            )
            act = torch.ops.strix.mxfp4_moe_gemv(
                x, w1, s1, None, ids, intermediate, hidden, False, 1, clamp, True
            )
            down = torch.ops.strix.mxfp4_moe_gemv(
                act, w2, s2, weights, ids, hidden, intermediate, True, 0, 0.0, False
            )
        else:
            # Masked (-1) routes: zeroed in the routing weights (a multiply, so no
            # .any() sync), because the aligner remaps -1 to expert zero.
            weights = (topk_weights.float() * (ids >= 0)).contiguous().view(-1)
            # 64-row tiles past 1536 tokens, 128-row tiles from 3072 tokens:
            # beats 64-row tiles at T=4096 (-8.3%) and T=8192 (-7.3% zipf).
            block_m = (
                16
                if tokens <= 64
                else (32 if tokens <= 1536 else (64 if tokens < 3072 else 128))
            )
            sorted_io = tokens >= 256
            sorted_ids, expert_ids, num_padded = moe_align_block_size(
                ids.clamp_min(0), block_m, num_experts, pad_sorted_ids=True
            )
            act = torch.ops.strix.mxfp4_moe_gemm(
                x,
                w1,
                s1,
                None,
                sorted_ids,
                expert_ids,
                num_padded,
                intermediate,
                hidden,
                topk,
                False,
                block_m,
                1,
                clamp,
                True,
                sorted_io,
            )
            down = torch.ops.strix.mxfp4_moe_gemm(
                act,
                w2,
                s2,
                weights,
                sorted_ids,
                expert_ids,
                num_padded,
                hidden,
                intermediate,
                1,
                True,
                block_m,
                0,
                0.0,
                False,
                sorted_io,
            )
        if (
            norm_w is not None
            and not disabled("moe_topk_sum")
            and _has_moe_topk_sum_rmsnorm_op()
            and down.is_cuda
            and down.dtype == torch.bfloat16
            and down.is_contiguous()
            and hidden % 8 == 0
            and norm_w.is_cuda
            and norm_w.is_contiguous()
            and norm_w.dtype in (torch.bfloat16, torch.float32)
            and norm_w.ndim == 1
            and norm_w.shape[0] == hidden
            and (
                torch.compiler.is_compiling()
                or (down.data_ptr() % 16 == 0 and norm_w.data_ptr() % 16 == 0)
            )
        ):
            return torch.ops.strix.moe_topk_sum_rmsnorm_bf16(
                down, tokens, topk, norm_w, float(norm_eps)
            )
        if (
            not disabled("moe_topk_sum")
            and _has_moe_topk_sum_op()
            and down.is_cuda
            and down.dtype == torch.bfloat16
            and down.is_contiguous()
            and hidden % 8 == 0
            and (torch.compiler.is_compiling() or down.data_ptr() % 16 == 0)
        ):
            out = torch.ops.strix.moe_topk_sum_bf16(down, tokens, topk)
        else:
            out = down.view(tokens, topk, hidden).sum(dim=1, dtype=torch.float32).to(
                x.dtype
            )
        return _apply_rmsnorm_ref(out, norm_w, norm_eps) if norm_w is not None else out

    fused_mxfp4_experts._strix = True  # type: ignore[attr-defined]
    return fused_mxfp4_experts


def _wrap_latent_moe_forward(orig):
    def forward(
        self,
        ffn_input,
        router_input: torch.Tensor,
        down_proj_input,
    ):
        router_logits, _ = self.gate(router_input)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        routed = call_routed_experts_normed(self, routed_input, router_logits)
        routed, _ = self.routed_expert_up_proj(routed)
        return routed, self.shared_experts(ffn_input)

    forward._strix = True  # type: ignore[attr-defined]
    return forward


def _patch_experts() -> None:
    from vllm.models.mistral.mistral5.amd import moe as ml5_moe
    from vllm.models.mistral.mistral5.amd import mxfp4_routed_experts

    experts = mxfp4_routed_experts.MistralMxfp4TritonExperts
    orig_device = experts._supports_current_device
    if not getattr(orig_device, "_strix", False):

        def _supports_current_device() -> bool:
            from vllm.platforms.rocm import on_gfx1151

            if on_gfx1151():
                return True
            return orig_device()

        _supports_current_device._strix = True  # type: ignore[attr-defined]
        experts._supports_current_device = staticmethod(_supports_current_device)

    orig_fused = mxfp4_routed_experts.fused_mxfp4_experts
    if not getattr(orig_fused, "_strix", False):
        mxfp4_routed_experts.fused_mxfp4_experts = _wrap_fused(orig_fused)

    _ensure_ml5_routed_experts_normed_op()
    moe_cls = getattr(ml5_moe, "MistralLatentMoE", None)
    if moe_cls is not None and not getattr(moe_cls.forward, "_strix", False):
        moe_cls.forward = _wrap_latent_moe_forward(moe_cls.forward)
        _log_once(
            "moe_topk_sum_rmsnorm",
            "MistralLatentMoE.forward (using strix moe_topk_sum_rmsnorm_bf16)",
            "bf16 fused routed top-k sum + RMSNorm",
        )


def _has_wide_residual_op() -> bool:
    try:
        torch.ops.strix.wide_residual_read_norm_bf16  # noqa: B018
        torch.ops.strix.wide_residual_write_read_norm_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _has_wide_residual_read2_op() -> bool:
    try:
        torch.ops.strix.wide_residual_write_read2_norm_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _wide_wrn_ok(
    streams: torch.Tensor,
    update: torch.Tensor,
    w_conn,
    r_conn,
    norm,
    update2: torch.Tensor | None = None,
) -> bool:
    s = w_conn.num_residuals
    ok = (
        streams.is_cuda
        and update.is_cuda
        and streams.dtype == torch.bfloat16
        and update.dtype == torch.bfloat16
        and norm.weight.dtype in (torch.bfloat16, torch.float32)
        and streams.dim() == 2
        and update.dim() == 2
        and streams.is_contiguous()
        and update.is_contiguous()
        and r_conn.num_residuals == s
        and streams.shape[-1] % s == 0
        and (streams.shape[-1] // s) % 8 == 0
        and update.shape[-1] == streams.shape[-1] // s
    )
    if update2 is not None:
        ok = (
            ok
            and update2.is_cuda
            and update2.dtype == torch.bfloat16
            and update2.dim() == 2
            and update2.is_contiguous()
            and update2.shape == update.shape
        )
    return ok


def _wide_wrn2_ok(
    streams: torch.Tensor,
    update: torch.Tensor,
    w_conn,
    r_conn1,
    norm1,
    r_conn2,
    norm2,
    update2: torch.Tensor | None = None,
) -> bool:
    return (
        _has_wide_residual_read2_op()
        and _wide_wrn_ok(streams, update, w_conn, r_conn1, norm1, update2=update2)
        and r_conn2.num_residuals == w_conn.num_residuals
        and norm2.weight.dtype in (torch.bfloat16, torch.float32)
    )


def _wrap_wide_residual_read_norm(orig):
    def read_normed(self, hidden_states: torch.Tensor, norm) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and norm.weight.dtype in (torch.bfloat16, torch.float32)
            and hidden_states.dim() == 2
            and hidden_states.is_contiguous()
            and hidden_states.shape[-1] % self.num_residuals == 0
            and (hidden_states.shape[-1] // self.num_residuals) % 8 == 0
        ):
            return torch.ops.strix.wide_residual_read_norm_bf16(
                hidden_states,
                self.read_logit,
                norm.weight,
                float(norm.variance_epsilon),
            )
        return orig(self, hidden_states, norm)

    read_normed._strix = True  # type: ignore[attr-defined]
    return read_normed


def _wrap_decoder_layer_forward(gdp_cls, latent_moe_cls):
    from .abliteration import (
        has_bound_attn_projection,
        has_bound_projection,
        project_post_attn,
        project_post_layer,
        validate_residual_dtype,
    )

    def forward(
        self, positions: torch.Tensor, residual_streams: torch.Tensor
    ) -> torch.Tensor:
        validate_residual_dtype(self, residual_streams)
        normed = self.attention_wide_residual.read_normed(
            residual_streams, self.input_layernorm
        )
        shortcut = None
        if isinstance(self.mlp, latent_moe_cls):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            shortcut = self.mlp.shortcut_wide_residual.read_normed(
                residual_streams, self.mlp.shortcut_norm
            )

        if isinstance(self.self_attn, gdp_cls):
            update = self.self_attn(positions, normed)
        else:
            update = self.self_attn(normed, normed_hidden_states=normed)

        if self.mlp is None:
            residual_streams = self.attention_wide_residual.write(
                residual_streams, update
            )
            if has_bound_projection(self):
                residual_streams = project_post_layer(residual_streams, self)
            return residual_streams
        assert self.ffn_wide_residual is not None
        assert self.post_attention_layernorm is not None
        if not has_bound_attn_projection(self) and _wide_wrn_ok(
            residual_streams,
            update,
            self.attention_wide_residual,
            self.ffn_wide_residual,
            self.post_attention_layernorm,
        ):
            residual_streams, ffn_input = (
                torch.ops.strix.wide_residual_write_read_norm_bf16(
                    residual_streams,
                    update,
                    self.attention_wide_residual.write_logit,
                    self.attention_wide_residual.retention_logit,
                    float(self.attention_wide_residual.max_forget),
                    self.ffn_wide_residual.read_logit,
                    self.post_attention_layernorm.weight,
                    float(self.post_attention_layernorm.variance_epsilon),
                )
            )
        else:
            residual_streams = self.attention_wide_residual.write(
                residual_streams, update
            )
            if has_bound_attn_projection(self):
                residual_streams = project_post_attn(residual_streams, self)
            ffn_input = self.ffn_wide_residual.read_normed(
                residual_streams, self.post_attention_layernorm
            )
        if isinstance(self.mlp, latent_moe_cls):
            assert shortcut is not None
            routed, shared = self.mlp(ffn_input, shortcut, shortcut)
            update = routed + shared
        else:
            update = self.mlp(ffn_input)
        residual_streams = self.ffn_wide_residual.write(residual_streams, update)
        if has_bound_projection(self):
            residual_streams = project_post_layer(residual_streams, self)
        return residual_streams

    forward._strix = True  # type: ignore[attr-defined]
    return forward


def _wrap_model_forward(gdp_cls, latent_moe_cls, get_pp_group_fn, intermediate_cls):
    from .abliteration import (
        has_bound_attn_projection,
        has_bound_projection,
        layer_at,
        project_post_attn,
        project_post_layer,
        validate_residual_dtype,
    )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        if get_pp_group_fn().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]

        validate_residual_dtype(self, residual_streams)
        prev_write = None
        pending = None
        pending2 = None
        for idx in range(self.start_layer, self.end_layer):
            layer = layer_at(self, idx)
            is_moe = isinstance(layer.mlp, latent_moe_cls)
            shortcut = None
            if (
                pending is not None
                and is_moe
                and _wide_wrn2_ok(
                    residual_streams,
                    pending,
                    prev_write,
                    layer.attention_wide_residual,
                    layer.input_layernorm,
                    layer.mlp.shortcut_wide_residual,
                    layer.mlp.shortcut_norm,
                    update2=pending2,
                )
            ):
                residual_streams, normed, shortcut = (
                    torch.ops.strix.wide_residual_write_read2_norm_bf16(
                        residual_streams,
                        pending,
                        pending2,
                        prev_write.write_logit,
                        prev_write.retention_logit,
                        float(prev_write.max_forget),
                        layer.attention_wide_residual.read_logit,
                        layer.input_layernorm.weight,
                        float(layer.input_layernorm.variance_epsilon),
                        layer.mlp.shortcut_wide_residual.read_logit,
                        layer.mlp.shortcut_norm.weight,
                        float(layer.mlp.shortcut_norm.variance_epsilon),
                    )
                )
            elif pending is not None and _wide_wrn_ok(
                residual_streams,
                pending,
                prev_write,
                layer.attention_wide_residual,
                layer.input_layernorm,
                update2=pending2,
            ):
                residual_streams, normed = (
                    torch.ops.strix.wide_residual_write_read_norm_bf16(
                        residual_streams,
                        pending,
                        prev_write.write_logit,
                        prev_write.retention_logit,
                        float(prev_write.max_forget),
                        layer.attention_wide_residual.read_logit,
                        layer.input_layernorm.weight,
                        float(layer.input_layernorm.variance_epsilon),
                        pending2,
                    )
                )
            else:
                if pending is not None:
                    merged = pending if pending2 is None else (pending + pending2)
                    residual_streams = prev_write.write(residual_streams, merged)
                normed = layer.attention_wide_residual.read_normed(
                    residual_streams, layer.input_layernorm
                )
            if shortcut is None and is_moe:
                assert layer.mlp.shortcut_wide_residual is not None
                assert layer.mlp.shortcut_norm is not None
                shortcut = layer.mlp.shortcut_wide_residual.read_normed(
                    residual_streams, layer.mlp.shortcut_norm
                )

            if isinstance(layer.self_attn, gdp_cls):
                update = layer.self_attn(positions, normed)
            else:
                update = layer.self_attn(normed, normed_hidden_states=normed)

            if layer.mlp is None:
                if has_bound_projection(layer):
                    # The post-layer hook needs the fully written state.  Do
                    # not leave this update pending for the next layer/final
                    # readout, where it would be written a second time.
                    residual_streams = layer.attention_wide_residual.write(
                        residual_streams, update
                    )
                    residual_streams = project_post_layer(residual_streams, layer)
                    prev_write = None
                    pending = None
                    pending2 = None
                else:
                    prev_write = layer.attention_wide_residual
                    pending = update
                    pending2 = None
                continue

            assert layer.ffn_wide_residual is not None
            assert layer.post_attention_layernorm is not None
            if not has_bound_attn_projection(layer) and _wide_wrn_ok(
                residual_streams,
                update,
                layer.attention_wide_residual,
                layer.ffn_wide_residual,
                layer.post_attention_layernorm,
            ):
                residual_streams, ffn_input = (
                    torch.ops.strix.wide_residual_write_read_norm_bf16(
                        residual_streams,
                        update,
                        layer.attention_wide_residual.write_logit,
                        layer.attention_wide_residual.retention_logit,
                        float(layer.attention_wide_residual.max_forget),
                        layer.ffn_wide_residual.read_logit,
                        layer.post_attention_layernorm.weight,
                        float(layer.post_attention_layernorm.variance_epsilon),
                    )
                )
            else:
                residual_streams = layer.attention_wide_residual.write(
                    residual_streams, update
                )
                if has_bound_attn_projection(layer):
                    residual_streams = project_post_attn(residual_streams, layer)
                ffn_input = layer.ffn_wide_residual.read_normed(
                    residual_streams, layer.post_attention_layernorm
                )
            if is_moe:
                assert shortcut is not None
                routed, shared = layer.mlp(ffn_input, shortcut, shortcut)
                pending = routed
                pending2 = shared
            else:
                pending = layer.mlp(ffn_input)
                pending2 = None
            prev_write = layer.ffn_wide_residual
            if has_bound_projection(layer):
                # Attention -> FFN read-norm fusion above is complete.  Only
                # now materialize the FFN's final write, project all residual
                # branches, and clear both MoE/dense pending updates.
                merged = pending if pending2 is None else (pending + pending2)
                residual_streams = prev_write.write(residual_streams, merged)
                residual_streams = project_post_layer(residual_streams, layer)
                prev_write = None
                pending = None
                pending2 = None

        if not get_pp_group_fn().is_last_rank:
            if pending is not None:
                merged = pending if pending2 is None else (pending + pending2)
                residual_streams = prev_write.write(residual_streams, merged)
            return intermediate_cls({"hidden_states": residual_streams})

        if pending is not None and _wide_wrn_ok(
            residual_streams,
            pending,
            prev_write,
            self.wide_residual_readout,
            self.norm,
            update2=pending2,
        ):
            _, out = torch.ops.strix.wide_residual_write_read_norm_bf16(
                residual_streams,
                pending,
                prev_write.write_logit,
                prev_write.retention_logit,
                float(prev_write.max_forget),
                self.wide_residual_readout.read_logit,
                self.norm.weight,
                float(self.norm.variance_epsilon),
                pending2,
            )
            return out
        if pending is not None:
            merged = pending if pending2 is None else (pending + pending2)
            residual_streams = prev_write.write(residual_streams, merged)
        return self.wide_residual_readout.read_normed(residual_streams, self.norm)

    forward._strix = True  # type: ignore[attr-defined]
    return forward


def _patch_wide_residual() -> None:
    if disabled("wide_residual") or not _has_wide_residual_op():
        # With the cross-layer wrapper unavailable, the stock model can still
        # use the per-layer post-write projection hook.  The optimized per-layer
        # wrapper owns the same projection, so either marker is already a complete
        # hook and must not be wrapped again.
        from . import abliteration

        abliteration.install_stock_layer_hook()
        return
    from vllm.models.mistral.mistral5.amd.wide_residual import WideResidualReadout

    orig = WideResidualReadout.read_normed
    if not getattr(orig, "_strix", False):
        WideResidualReadout.read_normed = _wrap_wide_residual_read_norm(orig)
        _log_once(
            "wide_residual_rn",
            "wide_residual.read_normed (using strix wide_residual_read_norm_bf16)",
            "bf16 fused readout+RMSNorm",
        )

    from vllm.models.mistral.mistral5.amd import model as ml5_model

    layer_cls = getattr(ml5_model, "Mistral5DecoderLayer", None)
    if layer_cls is not None and not (
        getattr(layer_cls.forward, "_strix", False)
        or getattr(layer_cls.forward, "_strix_abliteration", False)
    ):
        gdp_cls = ml5_model.MistralGDPAttention
        latent_moe_cls = ml5_model.MistralLatentMoE
        layer_cls.forward = _wrap_decoder_layer_forward(gdp_cls, latent_moe_cls)
        _log_once(
            "wide_residual_wrn",
            "decoder_layer.forward (using strix wide_residual_write_read_norm_bf16)",
            "bf16 fused write+readout+RMSNorm",
        )

    model_cls = getattr(ml5_model, "Mistral5Model", None)
    if model_cls is not None and not getattr(model_cls.forward, "_strix", False):
        model_cls.forward = _wrap_model_forward(
            ml5_model.MistralGDPAttention,
            ml5_model.MistralLatentMoE,
            ml5_model.get_pp_group,
            ml5_model.IntermediateTensors,
        )
        _log_once(
            "wide_residual_model_wrn",
            "model.forward (using cross-layer strix wide_residual_write_read_norm_bf16)",
            "bf16 fused cross-layer write+readout+RMSNorm",
        )


def _has_clamped_relu2_op() -> bool:
    try:
        torch.ops.strix.clamped_relu2_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _wrap_clamped_relu2(orig):
    def clamped_relu2(x: torch.Tensor, clamp_scale: float, *, round_clamp: bool = False) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and clamp_scale > 0
        ):
            return torch.ops.strix.clamped_relu2_bf16(
                x, float(clamp_scale), bool(round_clamp)
            )
        return orig(x, clamp_scale, round_clamp=round_clamp)

    clamped_relu2._strix = True  # type: ignore[attr-defined]
    return clamped_relu2


def _patch_clamped_relu2() -> None:
    if disabled("clamped_relu2") or not _has_clamped_relu2_op():
        return
    from vllm.models.mistral.mistral5.amd import mlp, moe

    orig = getattr(mlp, "clamped_relu2", None)
    if orig is None:
        return
    if getattr(orig, "_strix", False):
        moe.clamped_relu2 = orig
        return
    wrapped = _wrap_clamped_relu2(orig)
    mlp.clamped_relu2 = wrapped
    if hasattr(moe, "clamped_relu2"):
        moe.clamped_relu2 = wrapped
    _log_once(
        "clamped_relu2_hip",
        "clamped_relu2 (using strix clamped_relu2_bf16)",
        "bf16 fused tanh+relu2",
    )


def register() -> None:
    if disabled(NAME):
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return
    _patch_mistral_image()
    _patch_verify_device()
    _patch_sparse_mqa_backend()
    _patch_sparse_mqa_impl()
    _patch_sparse_mqa_kernel()
    _patch_sparse_indexer()
    _patch_gdp_decode()
    _patch_gdp_prefill()
    _patch_gdp_gates()
    _patch_gdp_conv()
    _patch_router_gate()
    _patch_sigmoid_routing()
    from . import abliteration

    abliteration.register()
    _patch_wide_residual()
    _patch_clamped_relu2()
    from . import overlay

    overlay.register()
    if disabled(EXPERTS_NAME) or not _has_ops():
        return
    _patch_experts()
