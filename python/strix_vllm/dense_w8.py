# SPDX-License-Identifier: GPL-3.0-only
"""dense_w8: int8 decode copies of unquantized bf16 linear weights.

Decode on a bf16 model streams every dense weight once per step: on
Qwen3.8-Flash-Next (int4 experts, bf16 attention / GDN / shared-expert / HC
projections) that is ~9 GB and 67 % of a decode step, at the DRAM ceiling.
This keeps the bf16 weight for prefill (hipBLASLt) and adds a symmetric int8
copy (scale per 128-element group, or per channel when K is not a multiple
of 128) for batches of <= 8 rows, run on strix::w8a16_skinny_gemm: half the
bytes per step for ~+50 % of the dense weight memory.

Covers vLLM's UnquantizedLinearMethod layers and the ParallelLMHead (1.27 GB
at Qwen3.8's 248k vocabulary, 5.2 -> ~2.6 ms per step); `lookup(weight)`
hands the copy to ops that take a bare weight (the models/qwen4/exp.py HC mix).

Every layer's copy is checked once at load against the bf16 product on a
random row; a layer the kernel cannot take, or that disagrees, keeps bf16
only. STRIX_DISABLE=dense_w8 turns it off.

Measured on Qwen3.8-Flash-Next only, so it is on for that architecture alone
(strix_vllm.ARCH_GATED); STRIX_ENABLE=dense_w8 tries it on another model. The
copies stop at STRIX_DENSE_W8_MAX_GB (default 12, about 4.5 GB on QFN): on a
bf16 dense model they would otherwise add half the checkpoint (~27 GB on
Qwen3.8-27B), and the layers past the budget keep bf16 only.

Rows 9-64 (speculative verify) read the copy through strix::w8a16_stream_gemm
where ARCH_GATED["dense_w8_verify"] allows it (Raon-1-mini): see stream_ok.

STRIX_LM_HEAD_W8 (strix_vllm.lm_head_w8) takes the target's LM head instead.

dense_kmajor: converted weights of the shapes in _KMAJOR_SHAPES are stored
K-major (the same [N, K] tensor with strides (1, N)), so the bf16 prefill
GEMM runs as x @ W^T on a contiguous [K, N] operand, for which hipBLASLt
picks a faster kernel than for F.linear's layout. No extra memory.
"""

import os
import sys

import strix  # loads _C.so: torch.ops.strix.dense_w8* and strix._C
import torch

from strix_vllm import disabled, lm_head_w8, model_gate

# The per-forward routing, the row policies and the load-time quantization
# and check live in csrc/dispatch/dense_w8.cpp (strix::dense_w8,
# dense_w8_skinny_ok / dense_w8_stream_ok, dense_w8_convert), with the
# measurements behind them. The constants below are aliases of its values.
# skinny_ok, stream_ok, skinny_rows and stream_rows stay as Python copies for
# callers that run them in traced code (models/inkling2/model.py,
# models/qwen4/exp.py, apply_head below); tests/test_dispatch_dense_w8.py checks them against the ops.
MAX_SKINNY_BATCH_SIZE = strix._C.DENSE_W8_MAX_SKINNY_BATCH_SIZE
_W8_ALWAYS_ROWS = strix._C.DENSE_W8_ALWAYS_ROWS
_W8_LARGE_NUMEL = strix._C.DENSE_W8_LARGE_NUMEL
STREAM_MAX_ROWS = strix._C.DENSE_W8_STREAM_MAX_ROWS

# A fresh import forgets STRIX_DENSE_W8_STREAM_MIN as the C++ op read it.
torch.ops.strix.dispatch_init("dense_w8")


def skinny_ok(rows: int, w_q: torch.Tensor) -> bool:
    """Whether a matmul of `rows` rows should read the int8 copy `w_q`
    (strix::dense_w8_skinny_ok)."""
    return rows <= _W8_ALWAYS_ROWS or (
        rows <= MAX_SKINNY_BATCH_SIZE and w_q.numel() >= _W8_LARGE_NUMEL
    )


# "on": ARCH_GATED["dense_w8_verify"] as convert() decided it at the first
# layer; passed to strix::dense_w8 as stream_on. "min": the Python copy's
# STRIX_DENSE_W8_STREAM_MIN.
_STREAM: dict[str, object] = {"on": False, "min": None}


def _stream_min_rows() -> int:
    v = _STREAM["min"]
    if v is None:
        try:
            v = int(os.environ.get("STRIX_DENSE_W8_STREAM_MIN", "") or 0)
        except ValueError:
            v = 0
        _STREAM["min"] = v
    return int(v)


def stream_ok(rows: int, w_q: torch.Tensor, group: int) -> bool:
    """Whether a matmul of `rows` rows should read the int8 copy `w_q` through
    strix::w8a16_stream_gemm (strix::dense_w8_stream_ok)."""
    if not _STREAM["on"] or rows > STREAM_MAX_ROWS:
        return False
    lo = _stream_min_rows()
    if lo and rows < lo:
        return False
    k = w_q.size(1)
    return (group == 128 and k % 128 == 0) or (group == 0 and k % 64 == 0)


def stream_rows(x_2d: torch.Tensor) -> torch.Tensor:
    """`x_2d` as strix::w8a16_stream_gemm takes it: 16-byte aligned rows."""
    ok = (
        x_2d.stride(-1) == 1
        and x_2d.stride(0) % 8 == 0
        and x_2d.data_ptr() % 16 == 0
    )
    return x_2d if ok else x_2d.clone(memory_format=torch.contiguous_format)


def skinny_rows(x_2d: torch.Tensor) -> torch.Tensor:
    """`x_2d` as strix::w8a16_skinny_gemm takes it: packed rows."""
    return x_2d if x_2d.is_contiguous() else x_2d.contiguous()


# Module-path parts of vision encoders (layer.prefix): no copies there.
_VISION_PARTS = {"visual", "vision_tower", "vision_model", "vision_encoder"}
# Module-path parts whose bf16 weights must stay resident even under
# STRIX_DENSE_W8_DROP_BF16=1: tied/rescored heads, Qwen4 HC fused bf16 ops,
# and Inkling2 sliced/w4 projections.
_DROP_SKIP_PARTS = frozenset(
    {
        "lm_head",
        "embed_tokens",
        "input_mix_weight_down",
        "input_mix_weight_down_block_inject",
        "input_mix_weight_up",
        "qkvr",
        "wo_ud",
    }
)
_MAX_BYTES = float(os.environ.get("STRIX_DENSE_W8_MAX_GB") or "12") * 2**30
# weight.data_ptr() -> (w_q, w_s, group, cu_count) for every converted layer.
_BY_WEIGHT: dict[int, tuple] = {}


def drop_bf16_enabled() -> bool:
    """Whether STRIX_DENSE_W8_DROP_BF16 requests freeing original bf16 weights
    once an eligible w8a16_dequant-compatible int8 copy passes load checks."""
    return os.environ.get("STRIX_DENSE_W8_DROP_BF16", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def dropped(layer: torch.nn.Module) -> bool:
    """Whether `dense_w8` replaced `layer`'s bf16 weight with a 0-byte placeholder."""
    return bool(getattr(layer, "_strix_w8_dropped", False))


def can_drop_bf16(
    layer: torch.nn.Module,
    w: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    group: int,
    *,
    is_lm_head: bool = False,
) -> bool:
    """Whether `layer`'s bf16 weight can be safely freed and prefill routed
    through `torch.ops.strix.linear_w8a16` (`w8a16_dequant` + hipBLASLt)."""
    if is_lm_head:
        return False
    prefix_parts = set(str(getattr(layer, "prefix", "")).split("."))
    if _DROP_SKIP_PARTS & prefix_parts:
        return False
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or w._base is not None
    ):
        return False
    n, k = int(w.shape[0]), int(w.shape[1])
    if n < 16 or k <= 0 or k % 128 != 0 or group != 128:
        return False
    if (
        w_q.dtype != torch.uint8
        or w_q.dim() != 2
        or tuple(w_q.shape) != (n, k)
        or w_q.stride(1) != 1
        or w_q.stride(0) % 16 != 0
        or (w_q.data_ptr() % 16) != 0
    ):
        return False
    if (
        w_s.dtype not in (torch.bfloat16, torch.float16)
        or w_s.dim() != 2
        or tuple(w_s.shape) != (n, k // 128)
        or w_s.stride(1) != 1
    ):
        return False
    return hasattr(torch.ops.strix, "linear_w8a16")


def _drop_bf16_weight(
    layer: torch.nn.Module, dtype: torch.dtype, device: torch.device
) -> None:
    """Replace `layer.weight` with a 0-byte placeholder parameter so the
    original bf16 storage is freed while preserving parameter inspection."""
    placeholder = torch.nn.Parameter(
        torch.empty((0, 0), dtype=dtype, device=device), requires_grad=False
    )
    if "weight" in layer._parameters:
        del layer._parameters["weight"]
        layer.register_parameter("weight", placeholder)
    else:
        layer.weight = placeholder

# (N, K) of bf16 weights stored K-major (see the module docstring). Qwen4-35B-A3B's
# shared-expert down projection, 2048 x 512, under a CUDA graph (ms, F.linear /
# K-major): 0.069 / 0.060 at 96 rows, 0.154 / 0.080 at 512, 0.476 / 0.211 at
# 2k, 1.56 / 0.75 at 8k, 3.00 / 1.45 at 16k (hot_candidates/qwen4_pf_gemm_kbench.py).
# Shapes measured and left row-major (no gain with the checkpoint's padded
# rows, or slower): 12288 x 2048, 9216 x 2048, 2048 x 4096, 1024 x 2048,
# 256 x 2048, 64 x 2048.
_KMAJOR_SHAPES = {(2048, 512)}


def _kmajor(layer: torch.nn.Module) -> None:
    w = layer.weight
    if (
        tuple(w.shape) in _KMAJOR_SHAPES
        and w.is_contiguous()
        and not disabled("dense_kmajor")
    ):
        w.data = w.data.t().contiguous().t()


def lookup(weight: torch.Tensor) -> tuple | None:
    """The int8 decode copy of a converted layer's bf16 weight, if any."""
    return _BY_WEIGHT.get(weight.data_ptr())


# Compatibility aliases (bench/ and the tests import these names).
_quantize = torch.ops.strix.dense_w8_quantize


def _impl(x_2d, weight, w_q, w_s, bias, cu_count, group):
    """strix::dense_w8 with the stream route as the process decided it."""
    return torch.ops.strix.dense_w8(
        x_2d, weight, w_q, w_s, bias, cu_count, group, bool(_STREAM["on"])
    )


def _has_stream_op() -> bool:
    try:
        torch.ops.strix.w8a16_stream_gemm  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


def register() -> None:
    if disabled("dense_w8"):
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.utils.platform_utils import num_compute_units

    logger = init_logger("vllm.strix")
    stats = {"layers": 0, "bytes": 0, "dropped": 0, "freed_bytes": 0}
    # Decided at the first layer, while vLLM's config names the model.
    gate: dict[str, bool] = {}
    # Cache self-check verdicts by (N, K, dtype, cu) so identical layer shapes
    # skip redundant fp32 reference matmuls and GPU->CPU syncs at load time.
    checked: dict[tuple[int, int, torch.dtype, int], int] = {}
    check_all = os.environ.get("STRIX_DENSE_W8_CHECK", "").lower() in ("1", "all", "true")

    def convert(layer: torch.nn.Module) -> None:
        # Unloaded draft placeholder heads (has_own_lm_head=False) are replaced
        # by the target's right after process_weights_after_loading; skip them.
        if getattr(layer, "_strix_skip_dense_w8", False):
            return
        # STRIX_LM_HEAD_W8 converts the target's LM head itself.
        if lm_head_w8.wants(layer):
            return
        if "on" not in gate:
            # The int8 copies run w8a16_skinny_gemm (bf16 activations staged and
            # dotted as bf16) and w8a16_stream_gemm (bf16 WMMA), so an
            # FP16_ACT_UNSAFE model reads them too.
            gate["on"] = model_gate("dense_w8")
            _STREAM["on"] = gate["on"] and _has_stream_op() and model_gate("dense_w8_verify")
        if not gate["on"]:
            return
        # A vision encoder runs one row per patch, never a decode-sized
        # batch: a copy of its linears is memory nobody reads.
        prefix_parts = set(str(getattr(layer, "prefix", "")).split("."))
        if _VISION_PARTS & prefix_parts:
            return
        # Inkling 2 Mini's STRIX_INKLING2_W4=1 builds int4-g32 copies of
        # qkvr/wo_ud; skip dead int8 copies of those weights.
        if (
            {"qkvr", "wo_ud"} & prefix_parts
            and os.environ.get("STRIX_INKLING2_W4", "1") == "1"
        ):
            return
        w = getattr(layer, "weight", None)
        if (
            w is None
            or w.dtype != torch.bfloat16
            or w.dim() != 2
            or not w.is_cuda
            or w.size(1) % 16
            or w.size(0) < 16
        ):
            return
        drop_on = drop_bf16_enabled()
        explicit_max = bool(os.environ.get("STRIX_DENSE_W8_MAX_GB", "").strip())
        max_bytes = (
            float(os.environ["STRIX_DENSE_W8_MAX_GB"]) * 2**30
            if explicit_max
            else _MAX_BYTES
        )
        # When dropping bf16 weights, each eligible layer frees ~50% net RAM,
        # so only enforce STRIX_DENSE_W8_MAX_GB if explicitly set (or when off).
        if (not drop_on or explicit_max) and stats["bytes"] + w.numel() > max_bytes:
            logger.warning_once(
                "libstrix: dense_w8 reached STRIX_DENSE_W8_MAX_GB=%.0f; "
                "further layers keep bf16 only",
                max_bytes / 2**30,
            )
            return
        cu = num_compute_units()
        geom = (w.size(0), w.size(1), w.dtype, cu)
        if check_all or geom not in checked:
            # First layer of this geometry (or STRIX_DENSE_W8_CHECK=all):
            # check against the bf16 product on one random row.
            w_q, w_s, group, status = torch.ops.strix.dense_w8_convert(w.data, cu)
            if not check_all:
                checked[geom] = status
            if status == strix._C.DENSE_W8_CONVERT_REFUSED:
                return
            if status != strix._C.DENSE_W8_CONVERT_OK:
                logger.warning_once("dense_w8: a layer's int8 copy disagrees; kept bf16")
                return
        else:
            status = checked[geom]
            if status != strix._C.DENSE_W8_CONVERT_OK:
                return
            w_q, w_s, group = torch.ops.strix.dense_w8_quantize(w.data)
        layer._strix_w8 = (w_q, w_s, group, cu)
        is_lm_head = isinstance(layer, ParallelLMHead)
        if drop_on and can_drop_bf16(
            layer, w, w_q, w_s, group, is_lm_head=is_lm_head
        ):
            bf16_bytes = w.numel() * w.element_size()
            w_dtype = w.dtype
            del w
            _drop_bf16_weight(layer, w_dtype, w_q.device)
            layer._strix_w8_dropped = True
            stats["dropped"] += 1
            stats["freed_bytes"] += bf16_bytes
            logger.info_once(
                "libstrix: STRIX_DENSE_W8_DROP_BF16=1 active "
                "(freeing bf16 weights after int8 validation; prefill via w8a16_dequant)"
            )
        else:
            _kmajor(layer)
            _BY_WEIGHT[layer.weight.data_ptr()] = layer._strix_w8
        stats["layers"] += 1
        stats["bytes"] += w_q.untyped_storage().nbytes() + w_s.untyped_storage().nbytes()

    def apply_w8(layer, x, bias, orig_apply, method):
        w8 = getattr(layer, "_strix_w8", None)
        if w8 is None:
            return orig_apply(method, layer, x, bias)
        w_q, w_s, group, cu = w8
        x_2d = x.reshape(-1, x.shape[-1])
        if getattr(layer, "_strix_w8_dropped", False):
            out = torch.ops.strix.linear_w8a16(x_2d, w_q, w_s, bias, cu, group)
            return out.reshape(*x.shape[:-1], w_q.size(0))
        out = torch.ops.strix.dense_w8(
            x_2d, layer.weight, w_q, w_s, bias, cu, group, bool(_STREAM["on"])
        )
        return out.reshape(*x.shape[:-1], layer.weight.size(0))

    lin_process = UnquantizedLinearMethod.process_weights_after_loading
    lin_apply = UnquantizedLinearMethod.apply

    def linear_process(self, layer: torch.nn.Module) -> None:
        lin_process(self, layer)
        convert(layer)

    def linear_apply(self, layer, x, bias=None):
        return apply_w8(layer, x, bias, lin_apply, self)

    # Each method is wrapped once per class: a second register() (the plugin
    # loaded twice, a fresh vLLM import) would nest the hooks around their own
    # wrappers and convert every layer twice.
    if not getattr(lin_apply, "strix_wrapped", False):
        linear_process.strix_wrapped = True
        linear_apply.strix_wrapped = True
        UnquantizedLinearMethod.process_weights_after_loading = linear_process
        UnquantizedLinearMethod.apply = linear_apply

    # The LM head only: input embeddings share the method but are gathered
    # by row, never multiplied.
    emb_process = UnquantizedEmbeddingMethod.process_weights_after_loading
    emb_apply = UnquantizedEmbeddingMethod.apply

    def embedding_process(self, layer: torch.nn.Module) -> None:
        emb_process(self, layer)
        if isinstance(layer, ParallelLMHead):
            convert(layer)

    def embedding_apply(self, layer, x, bias=None):
        return apply_w8(layer, x, bias, emb_apply, self)

    if not getattr(emb_apply, "strix_wrapped", False):
        embedding_process.strix_wrapped = True
        embedding_apply.strix_wrapped = True
        UnquantizedEmbeddingMethod.process_weights_after_loading = embedding_process
        UnquantizedEmbeddingMethod.apply = embedding_apply

    # Skip converting unloaded placeholder lm_head modules on drafters that
    # declare `has_own_lm_head = False`: load_eagle_model() replaces them with
    # the target's head immediately after process_weights_after_loading().
    try:
        from vllm.model_executor.model_loader import utils as loader_utils
    except ImportError:
        loader_utils = None
    if loader_utils is not None:
        orig_proc_all = getattr(loader_utils, "process_weights_after_loading", None)
        if orig_proc_all is not None and not getattr(
            orig_proc_all, "strix_dense_w8_wrapped", False
        ):

            def _process_weights_after_loading(model, *args, _orig=orig_proc_all, **kwargs):
                head = (
                    getattr(model, "lm_head", None)
                    if getattr(model, "has_own_lm_head", None) is False
                    else None
                )
                if head is not None:
                    head._strix_skip_dense_w8 = True
                try:
                    return _orig(model, *args, **kwargs)
                finally:
                    if head is not None and hasattr(head, "_strix_skip_dense_w8"):
                        delattr(head, "_strix_skip_dense_w8")

            _process_weights_after_loading.strix_dense_w8_wrapped = True
            loader_utils.process_weights_after_loading = _process_weights_after_loading
            for name, mod in list(sys.modules.items()):
                if (
                    mod is not None
                    and name.startswith("vllm")
                    and mod.__dict__.get("process_weights_after_loading") is orig_proc_all
                ):
                    mod.process_weights_after_loading = _process_weights_after_loading

    # fp32 heads (`head_dtype`, e.g. Inkling2's) skip quant_method.apply for
    # torch.mm(out_dtype=float32) on the bf16 weight; decode batches read the
    # int8 copy instead (bf16 output, upcast). Inkling 2 Mini's 201k-vocab
    # head: 5.3 ms per step in bf16.
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    head_apply = LogitsProcessor._apply_head

    def apply_head(self, lm_head, hidden_states, embedding_bias):
        w8 = getattr(lm_head, "_strix_w8", None)
        rows = hidden_states.reshape(-1, hidden_states.shape[-1]).size(0)
        if (
            w8 is None
            or self.head_dtype != torch.float32
            or (embedding_bias is not None and embedding_bias.dtype != hidden_states.dtype)
            or not (skinny_ok(rows, w8[0]) or stream_ok(rows, w8[0], w8[2]))
        ):
            return head_apply(self, lm_head, hidden_states, embedding_bias)
        out = apply_w8(lm_head, hidden_states, embedding_bias, emb_apply, None)
        return out.float()

    if not getattr(head_apply, "strix_wrapped", False):
        apply_head.strix_wrapped = True
        LogitsProcessor._apply_head = apply_head
