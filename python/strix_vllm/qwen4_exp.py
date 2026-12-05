# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.8-Flash-Next and Qwen4-35B-A3B (qwen4_exp) prefill swaps.

qsa_rows: QSA sparse attention for prefill. Two strix kernels:
- qsa_union_attn_bf16 (csrc/attn/qsa_union_bf16.hip) for a single request of
  at most _UNION_MAX_TOKENS tokens: 16 consecutive rows gather the union of
  their selections once, cheap while neighbouring rows select nearly the same
  tokens (early in a prompt);
- qsa_rows_attn_bf16 (csrc/attn/qsa_rows_bf16.hip) for longer requests and
  every batched prefill: one query row per wave pair, its 12 query heads (GQA
  12) as the WMMA columns over its own selected tokens; 1.5x vLLM's
  RDNA-tuned Triton kernel on real selections from 300 to 15k rows and 45k to
  205k context, and no position limit.
All three QSA kernels take GQA 12 (Flash-Next, 24 query heads) and GQA 8
(Qwen4-35B-A3B, 16 query heads) over head_dim 256 (_GROUPS).
An fp8 cache is cast to a bf16 copy of the pages each request uses, an int8
one dequantized (or read through the union kernel's compact fp16 copy); that
pays off from _MIN_ROWS rows. Smaller fp8 batches (decode, verify, the last
chunk of a prompt) take qsa_decode_fp8 (csrc/attn/qsa_decode_fp8.hip): the
per-row WMMA form reading the fp8 cache directly, each row's selection split
over blocks (2.3-4.8x vLLM's kernel at 1-16 rows; STRIX_DISABLE=qsa_decode).
Smaller int8 batches keep vLLM's kernel.

vLLM's AMD QSA module imports `qsa_sparse_paged_attention` from
`vllm.models.qwen4_exp.amd.ops.qsa` at call time, so swapping the module
attribute is enough.

qsa_indexer: the QSA indexer's paged scores for a single-request prefill on
strix::qsa_indexer_bf16 (1.1-1.7x vLLM's Triton kernel at 16k rows over 16k
to 128k context);
vLLM's qsa_select_paged_tokens calls `qsa_mqa_paged` from its module globals.

hc_up_gate_mix: the hyper-connection up projection fused with the gated mix
(strix::hc_up_gate_mix_bf16) from 512 rows: 5.2 vs 6.7 ms at 16k rows and no
[M, 4H] gate in memory; decode batches use dense_w8's int8 copy of the up
weight, other batches the unfused path (vLLM's GEMM, then hc_gate_mix).
vLLM's GatedResidual computes `hc_gate_mix(xn, input_mix_weight_up(lowrank))`.
The plugin gives input_mix_weight_up a forward that returns `(lowrank,
weight)` instead of the product (the layer stays a ReplicatedLinear) and
rebinds the module's `hc_gate_mix`, which sends such a pair to one custom op,
vllm.strix_hc_up_gate_mix. A vLLM that still has the `hc_up_gate_mix_impl`
hook of the older strix-vllm fork gets the same body through that hook.

hc_combine_norm: the combine of a block's output into the residual streams
plus their RMSNorm, one program per row from 512 rows (Triton, moved from the
strix-vllm fork: 9.2 -> 5.2 ms at 16k rows).

hc_dec_mix: GatedResidual.combine_and_mix (80 of Qwen4-35B-A3B's 81 HC sites
per step) as one custom op, vllm.strix_hc_combine_and_mix. Decode batches
(1-8 rows) run strix::hc_dec_mix: the combine, norm, down GEMV, silu, up GEMV
and gate mix in two kernels (three at 7-8 rows) on dense_w8's int8 copies of
the HC weights, instead of five (hc_combine_norm, two skinny GEMVs, hc_silu,
hc_gate_mix). Other batches run that chain inside the op as the traced model
did (strix_hc_combine_norm, the down linear's quant method, hc_silu,
strix_hc_up_gate_mix). Only modules whose shapes the kernel takes (4 streams
of a multiple of 512 columns, low rank a multiple of 128, down rows a
multiple of 16: Qwen4-35B-A3B, not Flash-Next's low rank 320) are routed to
the op; the rest keep vLLM's method.

hc_prefill_mix: inside that op, batches from _HC_MIN_ROWS rows of a module
with low rank 256 run strix::hc_prefill_mix_bf16 (csrc/gemm/hc_prefill_mix.hip)
instead of the chain: the combine, norm and down GEMM split by stream in one
kernel (the normed [M, 4C] never written), the stream reduce and silu, and the
up GEMM fused with the gate mix on the normed value rebuilt from the combined
streams. Under CUDA graphs at 2k rows 1.40 against 1.58 ms per site, at 8k
5.34 against 5.60; the outputs' error against fp32 equals the chain's.
"""

import math
import os
import types

import torch

from strix_vllm import disabled

# Rows from which an fp8 / int8 cache is converted for the strix kernel (the
# conversion reads every page a request uses). A bf16 cache takes the kernel
# from _BF16_MIN_ROWS. STRIX_QSA_MIN_ROWS lowers the floor for accuracy runs.
_MIN_ROWS = int(os.environ.get("STRIX_QSA_MIN_ROWS", "1024"))
_BF16_MIN_ROWS = 128
# A single-request chunk whose request is at most this long takes the union
# kernel: early in a prompt neighbouring rows select nearly the same tokens and
# a 16-row union is cheap (64k-token wikitext prefill, ms per QSA layer, union
# against per-row: 69 / 102 at 0-16k, 105 / 113 at 16-32k, 108 / 114 at
# 32-48k, 121 / 116 at 48-64k; one layer at 135k: 191 / 117).
_UNION_MAX_TOKENS = int(os.environ.get("STRIX_QSA_UNION_MAX_TOKENS", "49152"))
# fp8 batches below _MIN_ROWS (decode, verify) on strix::qsa_decode_fp8.
_decode_ok = False
# Query heads per KV head the QSA kernels take: Flash-Next 12, Qwen4-35B-A3B 8.
_GROUPS = (12, 8)
# vLLM's fp8 QSA cache (--kv-cache-dtype=fp8), viewed in the platform's flavor.
_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table) -> bool:
    """Shapes the strix QSA kernels take (dtype of the cache aside)."""
    return (
        block_table.dim() == 2
        and block_table.stride(1) == 1
        and block_table.dtype == torch.int32
        and q.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, torch.int8, *_FP8)
        and q.dim() == 3
        and q.shape[2] == 256
        and q.stride(2) == 1
        and k_cache.dim() == 4
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
        and q.shape[1] in tuple(g * k_cache.shape[2] for g in _GROUPS)
        and logical_indices.dtype == torch.int32
        and logical_indices.stride(1) == 1
    )


def _bf16_pages(cache, scale, block_table, tokens):
    """Each request's first `tokens` positions as a contiguous bf16 cache
    [reqs * pages, block, Hkv, 256] and its block table [reqs, pages]. fp8:
    vLLM's fp8 QSA cache has unit scales (its layer refuses others), so
    e4m3 -> bf16 is an exact cast; int8_per_token_head: scaled in fp32."""
    npages = -(-tokens // cache.shape[1])
    pages = block_table[:, :npages].reshape(-1).long()
    x = cache[pages]
    if scale is not None:
        x = (x.float() * scale[pages][..., None]).to(torch.bfloat16)
    else:
        x = x.to(torch.bfloat16)
    table = torch.arange(pages.numel(), device=cache.device, dtype=torch.int32)
    return x, table.view(block_table.shape[0], npages)


_HC_MIN_ROWS = 512
# hc_prefill_mix's op, set by _register_hc_dec_mix when it is on.
_HC_PF_OP = None


_IDX_MIN_ROWS = 128


def register() -> None:
    _register_qsa_rows()
    _register_qsa_indexer()
    _register_hc_up_gate_mix()
    _register_hc_combine_norm()
    _register_hc_dec_mix()


# Rows hc_dec_mix takes (its kernels are templated on 1-8).
_HC_DEC_MAX_ROWS = 8
_HC_LIN_METHOD = None


def _hc_dec_weights(residual, w_down, w_up, hc_count, lowrank):
    """dense_w8's int8 copies of the two HC weights when hc_dec_mix takes
    this call, else None."""
    from strix_vllm import dense_w8

    n = residual.shape[0]
    if not (
        1 <= n <= _HC_DEC_MAX_ROWS
        and hc_count == 4
        and residual.dtype == torch.bfloat16
        and residual.stride(1) == 1
        and residual.stride(0) % 8 == 0
        and residual.data_ptr() % 16 == 0
    ):
        return None
    wd8, wu8 = dense_w8.lookup(w_down), dense_w8.lookup(w_up)
    if wd8 is None or wu8 is None or wd8[2] != 128 or wu8[2] != 128:
        return None
    return wd8, wu8


def _hc_cam_chain(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    """combine_and_mix as the traced model runs it."""
    from vllm.models.qwen4_exp.amd.ops import hc as hc_ops

    out, xn = torch.ops.vllm.strix_hc_combine_norm(
        residual, block_output, injection, norm_w, eps, hc
    )
    # The down linear as its UnquantizedLinearMethod (with dense_w8's hook)
    # runs it; the method reads only the weight and its int8 copy.
    global _HC_LIN_METHOD
    if _HC_LIN_METHOD is None:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        _HC_LIN_METHOD = UnquantizedLinearMethod()
    from strix_vllm import dense_w8

    lin = types.SimpleNamespace(weight=w_down, _strix_w8=dense_w8.lookup(w_down))
    down = _HC_LIN_METHOD.apply(lin, xn)
    lowrank = hc_ops._hc_silu(down[:, :low], hc)
    y = _hc_up_gate_mix(xn, lowrank, w_up, hc, _hc_unfused)
    return out, y, down[:, low : low + hc]


def _hc_cam(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc: int,
    low: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w8 = _hc_dec_weights(residual, w_down, w_up, hc, low)
    if w8 is None and _hc_pf_ok(residual, block_output, injection, norm_w, w_down, w_up, hc, low):
        return _hc_prefill_mix(
            residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low
        )
    if w8 is None:
        return _hc_cam_chain(
            residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low
        )
    (wd_q, wd_s, _, _), (wu_q, wu_s, _, _) = w8
    n, d = residual.shape
    nd = w_down.shape[0]
    out = torch.empty_like(residual)
    xn = torch.empty_like(residual)
    down = residual.new_empty((n, nd))
    y = residual.new_empty((n, d // hc))
    part = torch.empty((hc, n, nd), dtype=torch.float32, device=residual.device)
    torch.ops.strix.hc_dec_mix(
        out, xn, down, y, part, residual, block_output.contiguous(), injection,
        norm_w, wd_q, wd_s, wu_q, wu_s, float(eps),
    )
    return out, y, down[:, low : low + hc]


def _hc_pf_ok(residual, block_output, injection, norm_w, w_down, w_up, hc, low) -> bool:
    """Whether strix::hc_prefill_mix_bf16 takes this call (its checks)."""
    if _HC_PF_OP is None:
        return False
    n, d = residual.shape
    return (
        n >= _HC_MIN_ROWS
        and hc == 4
        and low == 256
        and residual.dtype == block_output.dtype == torch.bfloat16
        and w_down.dtype == w_up.dtype == norm_w.dtype == injection.dtype == torch.bfloat16
        and d % (4 * 256) == 0
        and w_down.shape[0] >= low + hc
        and w_down.shape[1] == d
        and tuple(w_up.shape) == (d, low)
        and norm_w.numel() == d
        and norm_w.is_contiguous()
        and block_output.shape == (n, d // hc)
        and injection.shape[0] == n
        and injection.shape[1] >= hc
        and injection.stride(1) == 1
        and all(
            t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0
            for t in (residual, w_down, w_up)
        )
    )


def _hc_prefill_mix(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    n, d = residual.shape
    if not (
        block_output.stride(1) == 1
        and block_output.stride(0) % 8 == 0
        and block_output.data_ptr() % 16 == 0
    ):
        block_output = block_output.contiguous()
    out = torch.empty_like(residual)
    y = residual.new_empty((n, d // hc))
    down = residual.new_empty((n, w_down.shape[0]))
    lowrank = residual.new_empty((n, low))
    part = torch.empty((hc, n, low + hc), dtype=torch.float32, device=residual.device)
    rrms = torch.empty((n, hc), dtype=torch.float32, device=residual.device)
    _HC_PF_OP(
        out, y, down, lowrank, part, rrms, residual, block_output, injection, norm_w,
        w_down, w_up, float(eps),
    )
    return out, y, down[:, low : low + hc]


def _hc_cam_fake(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    n, d = residual.shape
    down = residual.new_empty((n, w_down.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, d // hc)),
        down[:, low : low + hc],
    )


def _hc_dec_module_ok(mod) -> bool:
    """A GatedResidual hc_dec_mix can take: per-stream norm, plain bf16
    linears, shapes inside the kernel's checks."""
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    down = getattr(mod, "input_mix_weight_down_block_inject", None)
    up = getattr(mod, "input_mix_weight_up", None)
    if not (
        mod.use_combine
        and getattr(mod.config, "hc_per_branch_norm", False)
        and isinstance(down, MergedColumnParallelLinear)
        and isinstance(up, ReplicatedLinear)
        and isinstance(down.quant_method, UnquantizedLinearMethod)
        and isinstance(up.quant_method, UnquantizedLinearMethod)
        and down.bias is None
        and up.bias is None
    ):
        return False
    hc, low = mod.hc_count, mod.hc_lowrank
    c = mod.hidden_size
    return (
        hc == 4
        and c % 512 == 0
        and c <= 4096
        and low % 128 == 0
        and low <= 512
        and down.weight.shape[0] % 16 == 0
        and down.weight.shape[0] >= low + hc
        and tuple(up.weight.shape) == (hc * c, low)
        and mod.hc_norm.weight.numel() == hc * c
    )


def _register_hc_dec_mix() -> None:
    if disabled("hc_dec_mix") or disabled("hc_combine_norm") or disabled("hc_up_gate_mix"):
        return
    try:
        torch.ops.strix.hc_dec_mix  # noqa: B018
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
    except (AttributeError, ImportError, RuntimeError):
        return
    gated = getattr(hcm, "GatedResidual", None)
    if gated is None or not hasattr(torch.ops.vllm, "strix_hc_combine_norm"):
        return
    global _HC_PF_OP
    if not disabled("hc_prefill_mix") and hasattr(torch.ops.strix, "hc_prefill_mix_bf16"):
        _HC_PF_OP = torch.ops.strix.hc_prefill_mix_bf16
    if not hasattr(torch.ops.vllm, "strix_hc_combine_and_mix"):
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op(
            op_name="strix_hc_combine_and_mix", op_func=_hc_cam, fake_impl=_hc_cam_fake
        )
    orig = gated.combine_and_mix

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        ok = getattr(self, "_strix_hc_dec", None)
        if ok is None:
            ok = self._strix_hc_dec = _hc_dec_module_ok(self)
        if not ok:
            return orig(self, hidden_states, prev_block_output, prev_injection)
        down = self.input_mix_weight_down_block_inject
        return torch.ops.vllm.strix_hc_combine_and_mix(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            down.weight,
            self.input_mix_weight_up.weight,
            self.config.rms_norm_eps,
            self.hc_count,
            self.hc_lowrank,
        )

    gated.combine_and_mix = combine_and_mix


def _register_hc_combine_norm() -> None:
    """hc_combine_norm (residual + gated block output, then the per-stream
    RMSNorm) with one program per row from _HC_MIN_ROWS rows; decode keeps
    vLLM's per-stream grid. GatedResidual calls its module's `hc_combine_norm`."""
    if disabled("hc_combine_norm"):
        return
    try:
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
        from vllm.models.qwen4_exp.amd.ops import hc
    except ImportError:
        return
    orig = getattr(hcm, "hc_combine_norm", None)
    if orig is None or hasattr(torch.ops.vllm, "strix_hc_combine_norm"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    from strix_vllm.qwen4_exp_triton import hc_combine_norm_rows

    def op(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, dim = residual.shape
        if not (
            n >= _HC_MIN_ROWS
            and dim % hc_count == 0
            and block_output.shape == (n, dim // hc_count)
            and injection_logits.shape == (n, hc_count)
            and residual.stride(1) == block_output.stride(1) == 1
            and injection_logits.stride(1) == 1
            and norm_weight.is_contiguous()
            and norm_weight.numel() in (dim // hc_count, dim)
        ):
            return hc._hc_combine_norm(
                residual, block_output, injection_logits, norm_weight, eps, hc_count
            )
        return hc_combine_norm_rows(
            residual, block_output, injection_logits, norm_weight, eps, hc_count
        )

    def op_fake(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return residual.new_empty(residual.shape), residual.new_empty(residual.shape)

    direct_register_custom_op(
        op_name="strix_hc_combine_norm", op_func=op, fake_impl=op_fake
    )

    def hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
        return torch.ops.vllm.strix_hc_combine_norm(
            residual, block_output, injection_logits, norm_weight, eps, hc_count
        )

    hcm.hc_combine_norm = hc_combine_norm


def _register_qsa_indexer() -> None:
    if disabled("qsa_indexer"):
        return
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as ops
    except ImportError:
        return
    orig = ops.qsa_mqa_paged

    def qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
        num_columns=None,
        score_scale=None,
        **kwargs,
    ):
        columns = (
            page_table.shape[1] * k_cache.shape[1] if num_columns is None else num_columns
        )
        if not (
            q.shape[0] >= _IDX_MIN_ROWS
            and columns > 0
            and page_table.dim() == 2
            and page_table.shape[0] == 1
            and q.dtype == k_cache.dtype == torch.bfloat16
            and q.dim() == 3
            and q.shape[1] == 4
            and q.shape[2] == 128
            and q.stride(2) == 1
            and q.stride(0) % 8 == 0
            and q.stride(1) % 8 == 0
            and k_cache.dim() == 4
            and k_cache.shape[2] == 1
            and k_cache.stride(3) == 1
            and query_positions.dtype == torch.int64
            and sequence_lengths.dtype == torch.int32
            and compress_ratio > 0
        ):
            return orig(
                q,
                k_cache,
                page_table,
                token_to_req,
                query_positions,
                sequence_lengths,
                compress_ratio,
                num_columns,
                score_scale,
                **kwargs,
            )
        divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
        logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
        visible = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
        torch.ops.strix.qsa_indexer_bf16(
            logits,
            visible,
            q,
            k_cache,
            page_table[0],
            query_positions.contiguous(),
            sequence_lengths,
            compress_ratio,
            float(divisor),
        )
        return logits, visible

    ops.qsa_mqa_paged = qsa_mqa_paged


def _hc_up_gate_mix(x, lowrank, weight, hc_count, unfused):
    """hc_gate_mix(x, lowrank @ weight.T, hc_count) on the fastest path for
    the batch; `unfused(x, lowrank, weight, hc_count)` otherwise."""
    from strix_vllm import dense_w8
    from vllm.models.qwen4_exp.amd.ops import hc

    if x.shape[0] <= dense_w8.MAX_SKINNY_BATCH_SIZE:
        w8 = dense_w8.lookup(weight)
        if (
            w8 is not None
            and lowrank.is_contiguous()
            and dense_w8.skinny_ok(x.shape[0], w8[0])
        ):
            # Decode: the int8 copy dense_w8 made of input_mix_weight_up.
            w_q, w_s, group, cu = w8
            gate = torch.ops.strix.w8a16_skinny_gemm(w_q, lowrank, w_s, None, cu, group)
            return hc._hc_gate_mix(x, gate, hc_count)
    if not (
        hc_count == 4
        and x.shape[0] >= _HC_MIN_ROWS
        and x.dtype == lowrank.dtype == weight.dtype == torch.bfloat16
        and lowrank.shape[1] % 64 == 0
        and x.stride(1) == lowrank.stride(1) == weight.stride(1) == 1
        and lowrank.stride(0) % 8 == 0
        and weight.stride(0) % 8 == 0
    ):
        return unfused(x, lowrank, weight, hc_count)
    y = x.new_empty((x.shape[0], x.shape[1] // hc_count))
    torch.ops.strix.hc_up_gate_mix_bf16(y, x, lowrank, weight)
    return y


def _hc_unfused(x, lowrank, weight, hc_count):
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    from vllm.models.qwen4_exp.amd.ops import hc

    gate = dispatch_unquantized_gemm()(None, lowrank, weight)
    return hc._hc_gate_mix(x, gate, hc_count)


def _register_hc_up_gate_mix() -> None:
    if disabled("hc_up_gate_mix"):
        return
    try:
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
        from vllm.models.qwen4_exp.amd.ops import hc
    except ImportError:
        return
    _install_hc_hook(hcm, hc)


def _install_hc_hook(hcm, hc) -> None:
    """Hook GatedResidual of the hyperconnection module `hcm` (ops module `hc`)."""
    unfused = getattr(hc, "hc_up_gate_mix_impl", None)
    if unfused is not None:
        # Older strix-vllm fork: its op calls this attribute per call.
        def impl(x, lowrank, weight, hc_count):
            return _hc_up_gate_mix(x, lowrank, weight, hc_count, unfused)

        hc.hc_up_gate_mix_impl = impl
        return

    orig_gate_mix = getattr(hcm, "hc_gate_mix", None)
    gated = getattr(hcm, "GatedResidual", None)
    if orig_gate_mix is None or gated is None:
        return

    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    if not hasattr(torch.ops.vllm, "strix_hc_up_gate_mix"):

        def op(
            x: torch.Tensor, lowrank: torch.Tensor, weight: torch.Tensor, hc_count: int
        ) -> torch.Tensor:
            return _hc_up_gate_mix(x, lowrank, weight, hc_count, _hc_unfused)

        def op_fake(
            x: torch.Tensor, lowrank: torch.Tensor, weight: torch.Tensor, hc_count: int
        ) -> torch.Tensor:
            return x.new_empty((x.shape[0], x.shape[1] // hc_count))

        direct_register_custom_op(
            op_name="strix_hc_up_gate_mix", op_func=op, fake_impl=op_fake
        )

    class _UpWeight(ReplicatedLinear):
        """input_mix_weight_up whose forward hands its input and weight to
        hc_gate_mix instead of multiplying them."""

        def forward(self, x):
            return x, self.weight

    orig_init = gated.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        up = getattr(self, "input_mix_weight_up", None)
        if (
            type(up) is ReplicatedLinear
            and isinstance(up.quant_method, UnquantizedLinearMethod)
            and up.bias is None
            and not up.return_bias
        ):
            up.__class__ = _UpWeight

    def hc_gate_mix(x, gate, hc_count):
        if isinstance(gate, tuple):
            lowrank, weight = gate
            return torch.ops.vllm.strix_hc_up_gate_mix(x, lowrank, weight, hc_count)
        return orig_gate_mix(x, gate, hc_count)

    gated.__init__ = __init__
    hcm.hc_gate_mix = hc_gate_mix


def _register_qsa_rows() -> None:
    if disabled("qsa_rows"):
        return
    global _decode_ok
    _decode_ok = not disabled("qsa_decode") and hasattr(torch.ops.strix, "qsa_decode_fp8")
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as ops
    except ImportError:
        return
    orig = ops.qsa_sparse_paged_attention

    def qsa_sparse_paged_attention(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None,
        k_scale=None, v_scale=None,
    ):
        int8 = k_cache.dtype == torch.int8
        converted = int8 or k_cache.dtype in _FP8
        rows = q.shape[0]
        scales = {} if k_scale is None else {"k_scale": k_scale, "v_scale": v_scale}
        if (
            k_cache.dtype in _FP8
            and rows < _MIN_ROWS
            and _decode_ok
            and _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table)
            and k_cache.shape[2] == 2
            and all(x.stride(i) % 16 == 0 for x in (k_cache, v_cache) for i in range(3))
        ):
            # Decode / verify (and small prefill chunks): the WMMA kernel
            # reads the fp8 cache directly, the selection split over blocks.
            if out is None:
                out = torch.empty_like(q)
            torch.ops.strix.qsa_decode_fp8(
                out, q, k_cache, v_cache, logical_indices, block_table,
                token_to_req.to(torch.int32) if block_table.shape[0] > 1 else None,
            )
            return out
        if (
            (int8 and k_scale is None)
            or rows < (_MIN_ROWS if converted else _BF16_MIN_ROWS)
            or not _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table)
        ):
            return orig(
                q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
                **scales,
            )
        single = block_table.shape[0] == 1
        capacity = block_table.shape[1] * k_cache.shape[1]
        union_ok = single and rows >= _MIN_ROWS
        tokens = 0
        if converted or (union_ok and capacity > _UNION_MAX_TOKENS):
            # The largest selected position (one host sync): the pages to
            # convert and the kernel's choice. Nothing selected: vLLM's kernel
            # writes the zeros.
            tokens = int(logical_indices.max()) + 1
            if tokens <= 0:
                return orig(
                    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                    out, **scales,
                )
        if out is None:
            out = torch.empty_like(q)
        if union_ok and (tokens or capacity) <= _UNION_MAX_TOKENS:
            if converted and not int8:  # fp8: a bf16 copy of the request's pages
                k16, pages = _bf16_pages(k_cache, None, block_table, tokens)
                v16, _ = _bf16_pages(v_cache, None, block_table, tokens)
                torch.ops.strix.qsa_union_attn_bf16(
                    out, q, k16, v16, logical_indices, pages[0], 0, None, None
                )
            else:  # bf16, or int8 through the kernel's compact fp16 copy
                torch.ops.strix.qsa_union_attn_bf16(
                    out, q, k_cache, v_cache, logical_indices, block_table[0],
                    tokens if int8 else 0, k_scale, v_scale,
                )
            return out
        if converted:
            table = block_table
            k_cache, block_table = _bf16_pages(k_cache, k_scale, table, tokens)
            v_cache, _ = _bf16_pages(v_cache, v_scale, table, tokens)
        torch.ops.strix.qsa_rows_attn_bf16(
            out, q, k_cache, v_cache, logical_indices, block_table,
            token_to_req.to(torch.int32) if block_table.shape[0] > 1 else None,
        )
        return out

    ops.qsa_sparse_paged_attention = qsa_sparse_paged_attention
