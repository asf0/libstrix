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
  in the int8 top-K. Fixed shapes and no host sync: CUDA-graph safe. Bitwise
  reproducible run to run: 1-4 rows keep the first form (torch.topk, bmm),
  more rows take the deterministic select / apply (csrc/dispatch/dense_w8.cpp
  header, "Reproducibility").
- `w4rescore`: `rescore` on an int4 copy instead (group 128, the layout of
  strix::w4a16_skinny_gemm, built by draft_head.pack_w4; 1-16 rows on the
  skinny op, 17-64 on w4a16_stream_gemm, more in 64-row chunks): a quarter of
  the bf16 bytes for the logits, the top STRIX_LM_HEAD_RESCORE_K recomputed
  from bf16 the deterministic way at every row count. Keeps the bf16 weight.
  A DFlash 2 draft with STRIX_DRAFT_HEAD_W4=128 that shares the head reuses
  the copy. STRIX_LM_HEAD_W4_MISS=1 (diagnostics, one extra bf16 head pass a
  step) counts the rows whose bf16 argmax is outside the int4 top-K, and
  logs the rate every 256 head calls and at exit.
- `w4w8rescore` (also opt-in via `STRIX_LM_HEAD_W8=w4rescore` +
  `STRIX_LM_HEAD_FREE_BF16=1`): int4 shortlist (`w4a16_skinny_gemm` /
  `w4a16_stream_gemm`) with the top STRIX_LM_HEAD_RESCORE_K rows rescored
  from a group-128 int8 copy (`w8a16`), freeing the bf16 `lm_head.weight`
  strictly when untied (`lm_head.weight` does not share storage with
  `embed_tokens.weight` and `tie_word_embeddings` is False; saves ~0.6–1.3 GiB
  on 248k–262k vocab models). Tied heads automatically fall back to exact
  `w4rescore` without allocating a redundant int8 copy. Rows above `max_rows`
  run `lm_head_w8` directly (no bf16 weight needed).
- `w2rescore`: `rescore` on an asymmetric int2 copy (group 64,
  strix::w2a16_skinny_gemm, built by draft_head.pack_w2). Keeps bf16.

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

import strix  # loads _C.so: torch.ops.strix.lm_head_w8* and strix._C
import torch

# The logits, the rescore, the quantization and the load check live in
# csrc/dispatch/dense_w8.cpp (strix::lm_head_w8, lm_head_w8_rescore,
# lm_head_w8_quantize, lm_head_w8_check), with the measurements behind them.
# Its other constants are strix._C.LM_HEAD_W8_*.
SKINNY_MAX_ROWS = strix._C.LM_HEAD_W8_SKINNY_MAX_ROWS
# mode -> (group, keep the bf16 weight and rescore the top K)
MODES = {
    "replace128": (128, False),
    "replace64": (64, False),
    "rescore": (128, True),
    "w4rescore": (128, True),
    "w4w8rescore": (128, False),
    "w2rescore": (64, True),
}
# Modes on the int4 / int2 copies.
W4_MODES = frozenset({"w4rescore", "w4w8rescore"})
W4W8_MODES = frozenset({"w4w8rescore"})
W2_MODES = frozenset({"w2rescore"})
W4_MAX_ROWS = strix._C.LM_HEAD_W4_MAX_ROWS
# STRIX_LM_HEAD_W4_MISS: head calls between two log lines.
_MISS_LOG_EVERY = 256
DEFAULT_RESCORE_K = 64
# Past these row counts hipBLASLt on the resident bf16 head beats int4 +
# rescore (K < 4096 crosses at 24 rows, K >= 5120 at 40-48).
_W4_MAX_ROWS_NARROW = 20
_W4_MAX_ROWS_WIDE = 32


def _w4_max_rows(k_dim: int) -> int:
    v = os.environ.get("STRIX_LM_HEAD_W4_MAX_ROWS", "").strip()
    if v:
        try:
            return max(0, int(v))
        except ValueError:
            pass
    return _W4_MAX_ROWS_WIDE if k_dim >= 4096 else _W4_MAX_ROWS_NARROW


def free_bf16_opt_in() -> bool:
    """Opt-in STRIX_LM_HEAD_FREE_BF16=1: upgrades `w4rescore` to `w4w8rescore`
    (int8 top-K rescore + freeing untied bf16 `lm_head.weight`)."""
    return os.environ.get("STRIX_LM_HEAD_FREE_BF16", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def mode() -> str | None:
    """The STRIX_LM_HEAD_W8 mode, or None when off or unknown."""
    m = os.environ.get("STRIX_LM_HEAD_W8", "").strip().lower()
    if not m or m in ("0", "off", "none"):
        return None
    if m == "w4rescore" and free_bf16_opt_in():
        return "w4w8rescore"
    return m if m in MODES else None


def is_tied_lm_head(
    layer: torch.nn.Module, embed_tokens: torch.nn.Module | None = None
) -> bool:
    """True when `layer.weight` shares storage with `embed_tokens.weight` (or,
    when `embed_tokens` is not supplied, vLLM's active `hf_config` reports
    `tie_word_embeddings=True`). Conservative: returns True whenever tied."""
    w = getattr(layer, "weight", None)
    if embed_tokens is not None:
        ew = getattr(embed_tokens, "weight", None)
        if isinstance(w, torch.Tensor) and isinstance(ew, torch.Tensor):
            if w.data_ptr() == ew.data_ptr():
                return True
            try:
                if w.untyped_storage().data_ptr() == ew.untyped_storage().data_ptr():
                    return True
            except RuntimeError:
                pass
        return False
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        hf_cfg = getattr(getattr(cfg, "model_config", None), "hf_config", None)
        if hf_cfg is not None:
            if bool(getattr(hf_cfg, "tie_word_embeddings", False)):
                return True
            text_cfg = getattr(hf_cfg, "text_config", None)
            if text_cfg is not None and bool(
                getattr(text_cfg, "tie_word_embeddings", False)
            ):
                return True
    except ImportError:
        pass
    return False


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

    m = mode()
    if m is None or disabled("lm_head_w8"):
        return False
    # No fp16-activation gate: head_logits runs w8a16_skinny_gemm (bf16
    # activations staged and dotted as bf16) up to 8 rows and w8a8_wmma_gemm
    # (per-group int8 activations) above, and the w4rescore modes run the bf16
    # w4a16 kernels, so an FP16_ACT_UNSAFE model is served too.
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    return isinstance(layer, ParallelLMHead) and _is_target_model()


def w4_miss_on() -> bool:
    return os.environ.get("STRIX_LM_HEAD_W4_MISS", "").strip() not in ("", "0")


def replaced(layer: torch.nn.Module) -> bool:
    """Whether `layer` is a converted head whose bf16 weight was dropped."""
    st = getattr(layer, "_strix_lm_w8", None)
    return st is not None and layer.weight.dtype == torch.uint8


# The ops under their Python names (tests and bench import these):
#   quantize(w, group, chunk_rows=8192) -> (w_q, w_s, w_s32)
#   head_logits(x_2d, w_q, w_s, w_s32, bias, cu_count, group) -> [M, N]
#   rescore_logits(x_2d, w_q, w_s, w_s32, weight, bias, cu_count, group, k,
#                  out_fp32) -> [M, N]
#   rescore_with_top(...same...) -> ([M, N], [M, k] indices)
#   check(weight, w_q, w_s, w_s32, cu_count, group, k) -> None or why
quantize = torch.ops.strix.lm_head_w8_quantize
head_logits = torch.ops.strix.lm_head_w8
rescore_logits = torch.ops.strix.lm_head_w8_rescore
rescore_with_top = torch.ops.strix.lm_head_w8_rescore_top
check = torch.ops.strix.lm_head_w8_check
#   w4_logits(x_2d, w_q4, w_s4, bias, group, n) -> [M, n]
#   w4_rescore_with_top(x_2d, w_q4, w_s4, weight, bias, group, k, out_fp32,
#                       stats=None) -> ([M, N], [M, k] indices)
#   select_top(logits, k) / apply_top(logits, top, weight, x, bias)
w4_logits = torch.ops.strix.lm_head_w4
w4_rescore_with_top = torch.ops.strix.lm_head_w4_rescore_top
select_top = torch.ops.strix.lm_head_rescore_select
apply_top = torch.ops.strix.lm_head_rescore_apply


def w2_logits(x, w_q2, w_sm2, bias, group: int, n: int) -> torch.Tensor:
    return torch.ops.strix.lm_head_w2(x, w_q2, w_sm2, bias, group, n)


def w2_rescore_with_top(
    x, w_q2, w_sm2, weight, bias, group: int, k: int, out_fp32: bool, stats=None
):
    return torch.ops.strix.lm_head_w2_rescore_top(
        x, w_q2, w_sm2, weight, bias, group, k, out_fp32, stats
    )


@torch.no_grad()
def check_w2(weight, w_q2, w_sm2, group: int, k: int) -> str | None:
    """None if the int2 head matches its dequantized weights on one seeded
    random row and the rescored argmax is the bf16 one on 16, else why."""
    from strix_vllm import draft_head as dh

    g = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(16, weight.size(1), device=weight.device, dtype=weight.dtype, generator=g)
    try:
        got = torch.ops.strix.w2a16_skinny_gemm(x[:1], w_q2, w_sm2, None, group)
        got = got.float()[0, : weight.size(0)]
        out, _ = w2_rescore_with_top(x, w_q2, w_sm2, weight, None, group, k, False)
    except RuntimeError as e:
        return f"kernel refused it ({e})"
    want = torch.empty(weight.size(0), device=weight.device)
    for r0 in range(0, weight.size(0), dh._CHUNK_ROWS):
        q, s, m = dh.quantize_w2(weight[r0 : r0 + dh._CHUNK_ROWS], group)
        want[r0 : r0 + q.size(0)] = dh.dequantize_w2(q, s, m, group) @ x[0].float()
    err = float((got - want).norm() / want.norm().clamp_min(1e-6))
    if not err < dh._MAX_ERR_W4:
        return f"relative error {err:.4f} (int2, 1 row)"
    ref = torch.nn.functional.linear(x, weight).float()
    top = ref.amax(-1)
    picked = ref.gather(1, out.argmax(-1, keepdim=True)).squeeze(1)
    if bool(((top - picked) > top.abs() * 2**-7).any()):
        return "rescored argmax differs from bf16"
    return None


@torch.no_grad()
def check_w4(weight, w_q4, w_s4, group: int, k: int) -> str | None:
    """None if the int4 head matches its dequantized weights on one seeded
    random row and the rescored argmax is the bf16 one on 16 (ties within
    one bf16 step count as equal), else why."""
    from strix_vllm import draft_head as dh

    g = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(16, weight.size(1), device=weight.device, dtype=weight.dtype, generator=g)
    try:
        got = torch.ops.strix.w4a16_skinny_gemm(x[:1], w_q4, w_s4, None, group, -1)
        got = got.float()[0, : weight.size(0)]
        out, _ = w4_rescore_with_top(x, w_q4, w_s4, weight, None, group, k, False)
    except RuntimeError as e:
        return f"kernel refused it ({e})"
    want = torch.empty(weight.size(0), device=weight.device)
    for r0 in range(0, weight.size(0), dh._CHUNK_ROWS):
        q, s = dh.quantize_w4(weight[r0 : r0 + dh._CHUNK_ROWS], group)
        want[r0 : r0 + q.size(0)] = dh.dequantize_w4(q, s, group) @ x[0].float()
    err = float((got - want).norm() / want.norm().clamp_min(1e-6))
    if not err < dh._MAX_ERR_W4:
        return f"relative error {err:.4f} (int4, 1 row)"
    ref = torch.nn.functional.linear(x, weight).float()
    top = ref.amax(-1)
    picked = ref.gather(1, out.argmax(-1, keepdim=True)).squeeze(1)
    if bool(((top - picked) > top.abs() * 2**-7).any()):
        return "rescored argmax differs from bf16"
    return None


def _replace_weight(layer: torch.nn.Module, w_q: torch.Tensor) -> None:
    """Swap the layer's bf16 `weight` parameter for the uint8 tensor, so the
    bf16 storage has no reference left (vLLM's replace_parameter would copy
    the smaller tensor into the old storage and free nothing)."""
    del layer._parameters["weight"]
    layer.register_parameter("weight", torch.nn.Parameter(w_q, requires_grad=False))


def rescore_apply_w8(
    logits: torch.Tensor,
    top: torch.Tensor,
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    x_2d: torch.Tensor,
    bias: torch.Tensor | None,
    group: int,
) -> torch.Tensor:
    """Deterministic CUDA-graph-safe top-K rescore gathering only the `M * K`
    selected rows from excess-128 uint8 `w_q8` [N, H] + `w_s8` [N, H // group].

    Dequantizes only the gathered `[M, K, H]` rows in fp32, computes the exact
    fixed-order fp32 dot product with `x_2d`, adds optional bias, rounds once
    to `logits.dtype`, caps all non-top entries at `exact.amin(-1, keepdim=True)`,
    and scatters `exact` back. Zero host syncs, fixed shapes."""
    m, k = int(top.size(0)), int(top.size(1))
    h = int(x_2d.size(1))
    if m == 0 or k == 0:
        return logits.clone()
    g = h // group
    flat_top = top.reshape(-1)
    q_rows = w_q8.index_select(0, flat_top).view(m, k, g, group)
    s_rows = w_s8.index_select(0, flat_top).view(m, k, g, 1)
    w_rows = ((q_rows.to(torch.float32) - 128.0) * s_rows.to(torch.float32)).view(m, k, h)
    exact = (w_rows * x_2d.to(torch.float32).unsqueeze(1)).sum(-1)
    if bias is not None:
        exact = exact + bias.to(torch.float32)[top]
    exact = exact.to(logits.dtype)
    out = torch.minimum(logits, exact.amin(-1, keepdim=True))
    out.scatter_(1, top, exact)
    return out


def w4w8_rescore_with_top(
    x_2d: torch.Tensor,
    w_q4: torch.Tensor,
    w_s4: torch.Tensor,
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    bias: torch.Tensor | None,
    group4: int,
    group8: int,
    k: int,
    out_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Int4 shortlist logits with deterministic top-K rescore from an int8 copy."""
    m, n = int(x_2d.size(0)), int(w_q8.size(0))
    k = min(int(k), n)
    if m == 0:
        dt = torch.float32 if out_fp32 else x_2d.dtype
        return (
            torch.empty((0, n), dtype=dt, device=x_2d.device),
            torch.empty((0, k), dtype=torch.int64, device=x_2d.device),
        )
    logits = w4_logits(x_2d, w_q4, w_s4, bias, group4, n)
    if out_fp32:
        logits = logits.to(torch.float32)
    chunk_rows = int(getattr(strix._C, "LM_HEAD_W8_RESCORE_ROWS", 64))
    if m <= chunk_rows:
        top = select_top(logits, k)
        return rescore_apply_w8(logits, top, w_q8, w_s8, x_2d, bias, group8), top
    out = torch.empty_like(logits)
    top_all = torch.empty((m, k), dtype=torch.int64, device=x_2d.device)
    for r0 in range(0, m, chunk_rows):
        r1 = min(r0 + chunk_rows, m)
        l_sl = logits[r0:r1]
        t_sl = select_top(l_sl, k)
        out[r0:r1] = rescore_apply_w8(l_sl, t_sl, w_q8, w_s8, x_2d[r0:r1], bias, group8)
        top_all[r0:r1] = t_sl
    return out, top_all


@torch.no_grad()
def check_w4w8(
    weight: torch.Tensor,
    w_q4: torch.Tensor,
    w_s4: torch.Tensor,
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    w_s32: torch.Tensor,
    cu_count: int,
    group: int,
    k: int,
) -> str | None:
    """Validate int4 shortlist + int8 top-K rescore and int8 fallback against bf16."""
    why_w8 = check(weight, w_q8, w_s8, w_s32, cu_count, group, 0)
    if why_w8 is not None:
        return why_w8
    from strix_vllm import draft_head as dh

    g = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(16, weight.size(1), device=weight.device, dtype=weight.dtype, generator=g)
    try:
        got = torch.ops.strix.w4a16_skinny_gemm(x[:1], w_q4, w_s4, None, group, -1)
        got = got.float()[0, : weight.size(0)]
        out, _ = w4w8_rescore_with_top(x, w_q4, w_s4, w_q8, w_s8, None, group, group, k, False)
    except RuntimeError as e:
        return f"kernel refused it ({e})"
    want = torch.empty(weight.size(0), device=weight.device)
    for r0 in range(0, weight.size(0), dh._CHUNK_ROWS):
        q, s = dh.quantize_w4(weight[r0 : r0 + dh._CHUNK_ROWS], group)
        want[r0 : r0 + q.size(0)] = dh.dequantize_w4(q, s, group) @ x[0].float()
    err = float((got - want).norm() / want.norm().clamp_min(1e-6))
    if not err < dh._MAX_ERR_W4:
        return f"relative error {err:.4f} (int4, 1 row)"
    ref = torch.nn.functional.linear(x, weight).float()
    top = ref.amax(-1)
    picked = ref.gather(1, out.argmax(-1, keepdim=True)).squeeze(1)
    # INT8 group-128 rescore has ~0.5% relative tolerance (2^-6) on near-ties.
    if bool(((top - picked) > top.abs() * 2**-6 + 1e-4).any()):
        return "w4w8 rescored argmax differs from bf16"
    return None


@torch.no_grad()
def convert(
    layer: torch.nn.Module,
    mode_name: str,
    cu_count: int,
    k: int = DEFAULT_RESCORE_K,
    *,
    embed_tokens: torch.nn.Module | None = None,
) -> tuple[int, int] | str:
    """Convert `layer` (a module with a bf16/fp16 [N, K] `weight`) in place.
    Returns (bytes added, bytes freed) as measured by the caching allocator,
    or why it was left alone."""
    if mode_name in W4W8_MODES and is_tied_lm_head(layer, embed_tokens):
        # Tied head shares storage with embed_tokens: freeing lm_head.weight
        # would free 0 bytes while wasting memory on an int8 copy. Fall back
        # cleanly to exact w4rescore using the already-resident tied bf16 weight.
        mode_name = "w4rescore"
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
    if mode_name in W2_MODES:
        from strix_vllm import draft_head as dh

        w_q, w_sm = dh.pack_w2(w.data, group)
        added = torch.cuda.memory_allocated(w.device) - before
        why = check_w2(w.data, w_q, w_sm, group, k)
        if why is not None:
            return why
        stats = (
            torch.zeros(3, dtype=torch.int64, device=w.device) if w4_miss_on() else None
        )
        max_rows = _w4_max_rows(w.size(1))
        layer._strix_lm_w8 = (
            w_q, w_sm, w.dtype, group, cu_count, k, "w2", stats, [0], max_rows
        )
        return added, 0
    if mode_name in W4W8_MODES:
        from strix_vllm import draft_head as dh

        w_q4, w_s4 = dh.pack_w4(w.data, group)
        w_q8, w_s8, w_s32 = quantize(w.data, group)
        added = torch.cuda.memory_allocated(w.device) - before
        why = check_w4w8(w.data, w_q4, w_s4, w_q8, w_s8, w_s32, cu_count, group, k)
        if why is not None:
            return why
        max_rows = _w4_max_rows(w.size(1))
        bf16_bytes = w.numel() * w.element_size()
        del w
        mid = torch.cuda.memory_allocated(w_q8.device)
        _replace_weight(layer, w_q8)
        freed = mid - torch.cuda.memory_allocated(w_q8.device)
        if freed < bf16_bytes:
            gc.collect()
            freed = mid - torch.cuda.memory_allocated(w_q8.device)
        layer._strix_lm_w8 = (
            w_q4,
            w_s4,
            (w_q8, w_s8, w_s32),
            group,
            cu_count,
            k,
            "w4w8",
            None,
            [0],
            max_rows,
        )
        return added, freed
    if mode_name in W4_MODES:
        from strix_vllm import draft_head as dh

        w_q, w_s = dh.pack_w4(w.data, group)
        added = torch.cuda.memory_allocated(w.device) - before
        why = check_w4(w.data, w_q, w_s, group, k)
        if why is not None:
            return why
        stats = (
            torch.zeros(3, dtype=torch.int64, device=w.device) if w4_miss_on() else None
        )
        # The row cap is read once, here: forward() runs per step and inside
        # CUDA graphs, where the environment cannot change under it.
        max_rows = _w4_max_rows(w.size(1))
        layer._strix_lm_w8 = (
            w_q, w_s, None, group, cu_count, k, "w4", stats, [0], max_rows
        )
        return added, 0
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
    *,
    skip_rescore: bool = False,
) -> torch.Tensor:
    """Logits of a converted head; out_dtype None = x's dtype."""
    st = layer._strix_lm_w8
    w_q, w_s, w_s32, group, cu, k = st[:6]
    x_2d = x.reshape(-1, x.shape[-1])
    in_dt = w_s32 if len(st) > 6 and st[6] == "w2" else w_s.dtype
    if x_2d.dtype != in_dt:
        x_2d = x_2d.to(in_dt)
    out_fp32 = out_dtype == torch.float32
    if len(st) > 6 and st[6] == "w2":
        stats = st[7]
        max_rows = st[9]
        if skip_rescore and stats is None:
            if max_rows > 0 and x_2d.size(0) > max_rows:
                fb = bias if bias is None or bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)
                out = torch.nn.functional.linear(x_2d, layer.weight, fb)
            else:
                out = w2_logits(x_2d, w_q, w_s, bias, group, layer.weight.size(0))
        elif stats is None and max_rows > 0 and x_2d.size(0) > max_rows:
            fb = bias if bias is None or bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)
            out = torch.nn.functional.linear(x_2d, layer.weight, fb)
        else:
            out, _ = w2_rescore_with_top(
                x_2d, w_q, w_s, layer.weight, bias, group, k, out_fp32, stats
            )
            if stats is not None:
                _log_miss(st, k)
    elif len(st) > 6 and st[6] == "w4w8":
        w_q8, w_s8, w_s32_8 = w_s32
        max_rows = st[9]
        if max_rows > 0 and x_2d.size(0) > max_rows:
            out = head_logits(x_2d, w_q8, w_s8, w_s32_8, bias, cu, group)
        elif skip_rescore:
            out = w4_logits(x_2d, w_q, w_s, bias, group, w_q8.size(0))
        else:
            out, _ = w4w8_rescore_with_top(
                x_2d, w_q, w_s, w_q8, w_s8, bias, group, group, k, out_fp32
            )
    elif len(st) > 6 and st[6] == "w4":
        stats = st[7]
        max_rows = st[9]
        if skip_rescore and stats is None:
            if max_rows > 0 and x_2d.size(0) > max_rows:
                fb = bias if bias is None or bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)
                out = torch.nn.functional.linear(x_2d, layer.weight, fb)
            else:
                out = w4_logits(x_2d, w_q, w_s, bias, group, layer.weight.size(0))
        elif stats is None and max_rows > 0 and x_2d.size(0) > max_rows:
            fb = bias if bias is None or bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)
            out = torch.nn.functional.linear(x_2d, layer.weight, fb)
        else:
            out, _ = w4_rescore_with_top(
                x_2d, w_q, w_s, layer.weight, bias, group, k, out_fp32, stats
            )
            if stats is not None:
                _log_miss(st, k)
    elif k and not skip_rescore:
        out = torch.ops.strix.lm_head_w8_rescore(
            x_2d, w_q, w_s, w_s32, layer.weight, bias, cu, group, k, out_fp32
        )
    else:
        out = torch.ops.strix.lm_head_w8(x_2d, w_q, w_s, w_s32, bias, cu, group)
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out.reshape(*x.shape[:-1], out.size(-1))


def miss_stats(layer: torch.nn.Module) -> tuple[int, int, int] | None:
    """(rows, bf16 argmax outside the int4 top k, returned argmax differs)
    counted so far under STRIX_LM_HEAD_W4_MISS, or None (host sync)."""
    st = getattr(layer, "_strix_lm_w8", None)
    if st is None or len(st) < 8 or st[7] is None:
        return None
    rows, miss, diff = (int(v) for v in st[7].tolist())
    return rows, miss, diff


def _miss_line(counts: tuple[int, int, int], k: int) -> str:
    rows, miss, diff = counts
    rate = 100.0 * miss / max(rows, 1)
    return (
        f"libstrix: lm_head w4rescore: {rows} rows, bf16 argmax outside the int4 top {k}: "
        f"{miss} ({rate:.4f} %), returned argmax differs: {diff}"
    )


def _log_miss(st, k: int) -> None:
    calls = st[8]
    calls[0] += 1
    if calls[0] % _MISS_LOG_EVERY or torch.cuda.is_current_stream_capturing():
        return
    from vllm.logger import init_logger

    rows, miss, diff = (int(v) for v in st[7].tolist())
    init_logger("vllm.strix").info(_miss_line((rows, miss, diff), k))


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
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.utils.platform_utils import num_compute_units

    k = rescore_k()

    def convert_logged(layer: torch.nn.Module) -> None:
        res = convert(layer, name, num_compute_units(), k)
        st_after = getattr(layer, "_strix_lm_w8", None)
        eff_name = (
            "w4rescore"
            if name in W4W8_MODES and st_after is not None and len(st_after) > 6 and st_after[6] == "w4"
            else name
        )
        bits = "int2" if eff_name in W2_MODES else ("int4" if eff_name in W4_MODES else "int8")
        if isinstance(res, str):
            logger.warning("libstrix: lm_head %s %s not applied: %s", bits, name, res)
            return
        added, freed = res
        if eff_name in W4W8_MODES:
            extra = f", top {k} rescored from int8"
        elif MODES[eff_name][1]:
            extra = f", top {k} rescored from bf16"
        else:
            extra = ""
        s_lbl = "scales/mins" if eff_name in W2_MODES else ("int8 + scales" if eff_name in W4W8_MODES else "scales")
        if replaced(layer) and freed <= 0:
            # vLLM's device_loading_context loop still holds a reference to the
            # old bf16 Parameter until it exits right after convert() returns.
            freed_mb = (layer.weight.numel() * 2) / 1e6
            freed_lbl = "bf16 released"
        else:
            freed_mb = freed / 1e6
            freed_lbl = "bf16 freed"
        logger.info(
            "libstrix: lm_head %s %s (%.0f MB %s + %s, %.0f MB %s%s)",
            bits,
            eff_name,
            added / 1e6,
            bits,
            s_lbl,
            freed_mb,
            freed_lbl,
            extra,
        )
        if (name in W4_MODES or name in W2_MODES) and w4_miss_on():
            import atexit

            # Only the 3-int stats tensor: closing over the layer would keep
            # the head's weights (and the draft's) alive for the whole process.
            st = getattr(layer, "_strix_lm_w8", None)
            stats = st[7] if st is not None and len(st) > 7 else None

            def log_at_exit():
                if stats is None:
                    return
                try:
                    c = tuple(int(v) for v in stats.tolist())
                except RuntimeError:  # the device is gone
                    return
                logger.info(_miss_line(c, k))

            atexit.register(log_at_exit)

    # The head's unquantized method is the embedding one, or the linear one
    # when a quantization config excludes lm_head. Wrapped after dense_w8, so
    # these run outside its hooks (dense_w8 skips a head this converts). A class
    # already wrapped (a second register()) is left alone: wrapping a wrapper
    # would make it its own fallback.
    for cls in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod):
        orig_process = cls.process_weights_after_loading
        orig_apply = cls.apply
        if getattr(orig_apply, "strix_lm_head_w8_wrapped", False):
            continue

        def process(self, layer, _orig=orig_process):
            _orig(self, layer)
            if wants(layer):
                convert_logged(layer)

        def apply(self, layer, x, bias=None, _orig=orig_apply):
            if getattr(layer, "_strix_lm_w8", None) is not None:
                return forward(layer, x, bias)
            return _orig(self, layer, x, bias)

        process.strix_lm_head_w8_wrapped = True
        apply.strix_lm_head_w8_wrapped = True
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
        skip_rescore = bool(getattr(self, "_strix_skip_rescore", False))
        return forward(lm_head, hidden_states, embedding_bias, out_dtype, skip_rescore=skip_rescore)

    if not getattr(head_apply, "strix_lm_head_w8_wrapped", False):
        apply_head.strix_lm_head_w8_wrapped = True
        LogitsProcessor._apply_head = apply_head
