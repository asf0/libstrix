# SPDX-License-Identifier: GPL-3.0-only
"""lm_head_w8: an int8 LM head, opt-in per run with STRIX_LM_HEAD_W8=<mode>.

A decode step reads the whole LM head once: on Qwen3.8-27B (248,320 x 5,120,
bf16, untied, left unquantized by the FP8, AWQ and INT8 checkpoints) that is
2.54 GB, ~10.8 ms of the step at 243 GB/s. This symmetric int8 copy (absmax
per group of `group` elements along K, scale stored in the weight dtype and
the weight rounded against that stored scale) halves the bytes. vLLM computes
logits for the sampled positions only, so the head sees 1 row per sequence in
prefill, 1 + drafts per sequence in a verify step and num_seqs in batched
decode. 1-8 rows run strix::w8a16_skinny_gemm (bf16 activations), more rows
strix::w8a8_wmma_gemm (activations quantized per (row, 128-group) in the op,
as the INT8 W8A16 checkpoint's linears).

Modes (unset or empty = off; STRIX_DISABLE=lm_head_w8 also turns it off):

- `replace128`: int8, group 128, and the bf16 weight is freed (the layer's
  `weight` parameter becomes the uint8 tensor). Every row count reads int8.
- `replace64`: the same with group 64 (both kernels take it; twice the scale
  bytes, smaller groups follow the weights' local range more closely).
- `rescore`: keeps the bf16 weight next to a group-128 int8 copy. Logits come
  from int8; per row the top STRIX_LM_HEAD_RESCORE_K (default 64) int8
  logits are recomputed from the gathered bf16 rows (bf16 x bf16 summed in
  fp32, rounded once to the logits dtype, as the bf16 head's GEMM does) and
  scattered back, and every other logit is capped at the smallest recomputed
  one. Greedy argmax then equals the bf16 head's whenever the bf16 argmax is
  in the int8 top-K. Fixed shapes and no host sync: CUDA-graph safe.

Only the target model's ParallelLMHead converts (vLLM's model tag
"backbone"): a draft with its own head keeps it, a draft that shares the
target's head gets the int8 one (and draft_head skips its FP8 copy for a
replaced head). Soft-capping and logit scaling stay in vLLM's LogitsProcessor
after the matmul; a tied head shares the embeddings' weight, which they keep,
so a replace mode frees nothing there. Each copy is checked once at load
against the bf16 product (1 row on the skinny op, 16 rows on the WMMA op;
rescore also checks its argmax); a head that fails keeps bf16 and logs why.
Takes precedence over dense_w8 for the head.
"""

import gc
import os

import torch

# Rows strix::w8a16_skinny_gemm takes; more rows run the W8A8 WMMA op.
SKINNY_MAX_ROWS = 8
# mode -> (group, keep the bf16 weight and rescore the top K)
MODES = {"replace128": (128, False), "replace64": (64, False), "rescore": (128, True)}
DEFAULT_RESCORE_K = 64
# Rows rescored per gather: k bf16 head rows each plus their fp32 copy
# (64 rows x 64 x 5120: 126 MB).
_RESCORE_ROWS = 64
# Rows quantized per pass: the fp32 temporaries of a 248k-row head would
# otherwise take ~15 GB at load.
_CHUNK_ROWS = 8192
# Row strides that are a multiple of 1 KiB alias in the gfx11 vector caches;
# such rows get 128 extra bytes (as linear._pack_w8_rows).
_WEIGHT_CLIFF_BYTES = 1024
_STRIDE_PAD_BYTES = 128
# Load-time check: largest relative error of the int8 logits against bf16 on
# random rows, on the skinny op (1 row) and on the WMMA op (16 rows, whose
# activations are int8 too).
_MAX_ERR_SKINNY = 0.02
_MAX_ERR_WMMA = 0.05


def mode() -> str | None:
    """The STRIX_LM_HEAD_W8 mode, or None when off or unknown."""
    m = os.environ.get("STRIX_LM_HEAD_W8", "").strip().lower()
    if not m or m in ("0", "off", "none"):
        return None
    return m if m in MODES else None


def rescore_k() -> int:
    v = os.environ.get("STRIX_LM_HEAD_RESCORE_K", "").strip()
    try:
        return max(1, int(v)) if v else DEFAULT_RESCORE_K
    except ValueError:
        return DEFAULT_RESCORE_K


def _is_target_model() -> bool:
    """Whether the model being loaded is the target (not a speculative draft,
    which vLLM loads under its own model tag)."""
    try:
        from vllm.compilation import backends
    except ImportError:
        return True
    return getattr(backends, "model_tag", "backbone") == "backbone"


def wants(layer: torch.nn.Module) -> bool:
    """Whether this module is an LM head this feature converts."""
    from strix_vllm import disabled

    if mode() is None or disabled("lm_head_w8"):
        return False
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    return isinstance(layer, ParallelLMHead) and _is_target_model()


def replaced(layer: torch.nn.Module) -> bool:
    """Whether `layer` is a converted head whose bf16 weight was dropped."""
    st = getattr(layer, "_strix_lm_w8", None)
    return st is not None and st[5] == 0 and layer.weight.dtype == torch.uint8


@torch.no_grad()
def quantize(
    w: torch.Tensor, group: int, chunk_rows: int = _CHUNK_ROWS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """bf16/fp16 [N, K] -> (uint8b128 [N, K] with padded rows, scales [N, K/group]
    in w's dtype for the skinny op, fp32 [K/group, N] for the WMMA op).

    The scale is rounded to w's dtype before the weight is divided by it, so
    the stored scale is the one the weight was rounded against (rounding it
    afterwards adds up to 0.4 % of systematic error per bf16 group)."""
    n, k = w.shape
    g = k // group
    pad = _STRIDE_PAD_BYTES if k % _WEIGHT_CLIFF_BYTES == 0 else 0
    buf = torch.empty((n, k + pad), dtype=torch.uint8, device=w.device)
    w_q = buf[:, :k]
    w_s = torch.empty((n, g), dtype=w.dtype, device=w.device)
    for r0 in range(0, n, chunk_rows):
        wf = w[r0 : r0 + chunk_rows].float().view(-1, g, group)
        s = (wf.abs().amax(-1) / 127.0).to(w.dtype)
        # A group that is (or rounds to) all zero: any scale stores q = 0.
        s.masked_fill_(s == 0, 1)
        q = torch.round(wf / s.float().unsqueeze(-1)).clamp_(-127, 127).add_(128)
        w_q[r0 : r0 + chunk_rows].copy_(q.view(-1, k))
        w_s[r0 : r0 + chunk_rows].copy_(s)
        del wf, q
    w_s32 = w_s.float().t().contiguous()
    return w_q, w_s, w_s32


def head_logits(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_s32: torch.Tensor,
    bias: torch.Tensor | None,
    cu_count: int,
    group: int,
) -> torch.Tensor:
    """x_2d [M, K] @ int8 head -> [M, N] in x's dtype."""
    m = x_2d.size(0)
    if m == 0:
        return x_2d.new_empty((0, w_q.size(0)))
    x_2d = x_2d.contiguous()
    if m <= SKINNY_MAX_ROWS:
        out = torch.ops.strix.w8a16_skinny_gemm(w_q, x_2d, w_s, None, cu_count, group)
    else:
        out = torch.ops.strix.w8a8_wmma_gemm(w_q, x_2d, w_s32)
    return out if bias is None else out + bias


def exact_logits(rows: torch.Tensor, x_2d: torch.Tensor) -> torch.Tensor:
    """rows [M, K', H] (bf16 head rows), x_2d [M, H] -> fp32 [M, K']: bf16
    products summed in fp32, unrounded (the bf16 GEMM's accumulator)."""
    return torch.bmm(rows.float(), x_2d.float().unsqueeze(-1)).squeeze(-1)


def rescore_logits(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_s32: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_count: int,
    group: int,
    k: int,
    out_fp32: bool,
) -> torch.Tensor:
    """int8 logits with each row's top k recomputed from the bf16 weight."""
    return rescore_with_top(
        x_2d, w_q, w_s, w_s32, weight, bias, cu_count, group, k, out_fp32
    )[0]


def rescore_with_top(
    x_2d, w_q, w_s, w_s32, weight, bias, cu_count, group, k, out_fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """rescore_logits and the [M, k] indices it recomputed."""
    logits = head_logits(x_2d, w_q, w_s, w_s32, bias, cu_count, group)
    if out_fp32:
        logits = logits.float()
    m, h = x_2d.shape
    k = min(k, logits.size(1))
    if m == 0:
        return logits, logits.new_empty((0, k), dtype=torch.long)
    top = torch.topk(logits, k, dim=-1, sorted=False).indices
    if m <= _RESCORE_ROWS:
        rows = weight.index_select(0, top.reshape(-1)).view(m, k, h)
        exact = exact_logits(rows, x_2d)
    else:
        # Prompt logprobs (one row per prompt token): bounded gathers.
        exact = torch.empty((m, k), dtype=torch.float32, device=logits.device)
        for r0 in range(0, m, _RESCORE_ROWS):
            t = top[r0 : r0 + _RESCORE_ROWS]
            rows = weight.index_select(0, t.reshape(-1)).view(t.size(0), k, h)
            exact[r0 : r0 + _RESCORE_ROWS] = exact_logits(
                rows, x_2d[r0 : r0 + _RESCORE_ROWS]
            )
    if bias is not None:
        exact = exact + bias.float()[top]
    exact = exact.to(logits.dtype)
    # Every logit outside the top k is at most the smallest recomputed one,
    # so an int8 overestimate cannot take the argmax from the rescored set.
    torch.minimum(logits, exact.amin(-1, keepdim=True), out=logits)
    logits.scatter_(1, top, exact)
    return logits, top


def _head_fake(x_2d, w_q, w_s, w_s32, bias, cu_count, group):
    return x_2d.new_empty((x_2d.size(0), w_q.size(0)))


def _rescore_fake(x_2d, w_q, w_s, w_s32, weight, bias, cu_count, group, k, out_fp32):
    return x_2d.new_empty(
        (x_2d.size(0), w_q.size(0)), dtype=torch.float32 if out_fp32 else x_2d.dtype
    )


_ops_registered = False


def register_ops() -> None:
    """torch.ops.vllm.strix_lm_head_w8 / strix_lm_head_w8_rescore: opaque to
    torch.compile (the row dispatch and top-k are not traced)."""
    global _ops_registered
    if _ops_registered:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="strix_lm_head_w8",
        op_func=head_logits,
        mutates_args=[],
        fake_impl=_head_fake,
    )
    direct_register_custom_op(
        op_name="strix_lm_head_w8_rescore",
        op_func=rescore_logits,
        mutates_args=[],
        fake_impl=_rescore_fake,
    )
    _ops_registered = True


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    want = want.float()
    return ((got.float() - want).norm() / want.norm().clamp_min(1e-6)).item()


@torch.no_grad()
def check(
    weight: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_s32: torch.Tensor,
    cu_count: int,
    group: int,
    k: int,
) -> str | None:
    """None if the int8 head matches the bf16 one on random rows, else why."""
    gen = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(
        16, weight.size(1), generator=gen, device=weight.device, dtype=weight.dtype
    )
    ref = torch.nn.functional.linear(x, weight)
    try:
        e1 = _rel_err(
            head_logits(x[:1], w_q, w_s, w_s32, None, cu_count, group), ref[:1]
        )
        e16 = _rel_err(head_logits(x, w_q, w_s, w_s32, None, cu_count, group), ref)
    except RuntimeError as e:
        return f"kernel refused it ({e})"
    if not (e1 < _MAX_ERR_SKINNY and e16 < _MAX_ERR_WMMA):
        return f"relative error {e1:.4f} (1 row) / {e16:.4f} (16 rows)"
    if k:
        out = rescore_logits(
            x, w_q, w_s, w_s32, weight, None, cu_count, group, k, False
        )
        best = out.argmax(-1)
        # Ties within one bf16 step of the max count as equal.
        top = ref.float().amax(-1)
        picked = ref.float().gather(1, best[:, None]).squeeze(1)
        if bool(((top - picked) > top.abs() * 2**-7).any()):
            return "rescored argmax differs from bf16"
    return None


def _replace_weight(layer: torch.nn.Module, w_q: torch.Tensor) -> None:
    """Swap the layer's bf16 `weight` parameter for the uint8 tensor, so the
    bf16 storage has no reference left (vLLM's replace_parameter would copy
    the smaller tensor into the old storage and free nothing)."""
    del layer._parameters["weight"]
    layer.register_parameter("weight", torch.nn.Parameter(w_q, requires_grad=False))


@torch.no_grad()
def convert(
    layer: torch.nn.Module, mode_name: str, cu_count: int, k: int = DEFAULT_RESCORE_K
) -> tuple[int, int] | str:
    """Convert `layer` (a module with a bf16/fp16 [N, K] `weight`) in place.
    Returns (bytes added, bytes freed) as measured by the caching allocator,
    or why it was left alone."""
    group, keep = MODES[mode_name]
    w = getattr(layer, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.dtype not in (torch.bfloat16, torch.float16)
        or w.dim() != 2
        or not w.is_cuda
    ):
        return "not a 2-D fp16/bf16 GPU weight"
    if getattr(layer, "_strix_lm_w8", None) is not None:
        return "already converted"
    if w.size(1) % 128:
        return f"K={w.size(1)} is not a multiple of 128"
    before = torch.cuda.memory_allocated(w.device)
    w_q, w_s, w_s32 = quantize(w.data, group)
    added = torch.cuda.memory_allocated(w.device) - before
    why = check(w.data, w_q, w_s, w_s32, cu_count, group, k if keep else 0)
    if why is not None:
        return why
    freed = 0
    if not keep:
        bf16_bytes = w.numel() * w.element_size()
        del w
        mid = torch.cuda.memory_allocated(w_q.device)
        _replace_weight(layer, w_q)
        freed = mid - torch.cuda.memory_allocated(w_q.device)
        if freed < bf16_bytes:
            # A reference cycle may still hold the old parameter.
            gc.collect()
            freed = mid - torch.cuda.memory_allocated(w_q.device)
    layer._strix_lm_w8 = (w_q, w_s, w_s32, group, cu_count, k if keep else 0)
    return added, freed


def forward(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Logits of a converted head; out_dtype None = x's dtype."""
    w_q, w_s, w_s32, group, cu, k = layer._strix_lm_w8
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != w_s.dtype:
        x_2d = x_2d.to(w_s.dtype)
    out_fp32 = out_dtype == torch.float32
    if k:
        out = torch.ops.vllm.strix_lm_head_w8_rescore(
            x_2d, w_q, w_s, w_s32, layer.weight, bias, cu, group, k, out_fp32
        )
    else:
        out = torch.ops.vllm.strix_lm_head_w8(x_2d, w_q, w_s, w_s32, bias, cu, group)
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out.reshape(*x.shape[:-1], out.size(-1))


def register() -> None:
    from strix_vllm import disabled

    raw = os.environ.get("STRIX_LM_HEAD_W8", "").strip()
    if not raw or disabled("lm_head_w8"):
        return
    from vllm.logger import init_logger

    logger = init_logger("vllm.strix")
    name = mode()
    if name is None:
        if raw.lower() not in ("0", "off", "none"):
            logger.warning(
                "libstrix: STRIX_LM_HEAD_W8=%s is not one of %s; lm_head stays bf16",
                raw,
                ", ".join(MODES),
            )
        return
    register_ops()
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.utils.platform_utils import num_compute_units

    k = rescore_k()

    def convert_logged(layer: torch.nn.Module) -> None:
        res = convert(layer, name, num_compute_units(), k)
        if isinstance(res, str):
            logger.warning("libstrix: lm_head int8 %s not applied: %s", name, res)
            return
        added, freed = res
        extra = f", top {k} rescored from bf16" if MODES[name][1] else ""
        logger.info(
            "libstrix: lm_head int8 %s (%.0f MB int8 + scales, %.0f MB bf16 freed%s)",
            name,
            added / 1e6,
            freed / 1e6,
            extra,
        )

    # The head's unquantized method is the embedding one, or the linear one
    # when a quantization config excludes lm_head. Wrapped after dense_w8, so
    # these run outside its hooks (dense_w8 skips a head this converts).
    for cls in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod):
        orig_process = cls.process_weights_after_loading
        orig_apply = cls.apply

        def process(self, layer, _orig=orig_process):
            _orig(self, layer)
            if wants(layer):
                convert_logged(layer)

        def apply(self, layer, x, bias=None, _orig=orig_apply):
            if getattr(layer, "_strix_lm_w8", None) is not None:
                return forward(layer, x, bias)
            return _orig(self, layer, x, bias)

        cls.process_weights_after_loading = process
        cls.apply = apply

    # The logits path proper; also covers an fp32 head (`head_dtype`), which
    # bypasses quant_method.apply for a torch.mm on the bf16 weight.
    head_apply = LogitsProcessor._apply_head

    def apply_head(self, lm_head, hidden_states, embedding_bias):
        if getattr(lm_head, "_strix_lm_w8", None) is None:
            return head_apply(self, lm_head, hidden_states, embedding_bias)
        hd = self.head_dtype
        out_dtype = None if hd is None or hd == hidden_states.dtype else hd
        return forward(lm_head, hidden_states, embedding_bias, out_dtype)

    LogitsProcessor._apply_head = apply_head
