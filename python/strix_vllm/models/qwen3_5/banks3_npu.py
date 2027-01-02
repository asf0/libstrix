# SPDX-License-Identifier: GPL-3.0-only
"""Unified Hybrid 3-Site 2-Bank NPU Super-Pipeline (STRIX_NPU_QWEN35_MODE=banks3)
for Qwen3.5 / Qwen3.6 / MiniCPM-V-4.7 MoE (hidden_size == 2048, e.g.
Qwen3.6-35B-A3B and MiniCPM-V-4.7-35B-A3B).

Registers ALL decoder layers (e.g. 30 GDN + 10 full-attention = 40 layers) in a
SINGLE NpuRuntime (shape GDN_IN, native K = hidden_size = 2048, banks = 3) with
ONE warmed program row count `prog` per step (zero hardware context switches):

  - Hybrid unsplit fast-path (STRIX_NPU_MIN_TOKENS <= N <
    STRIX_NPU_BANKS3_MIN_TOKENS, default 2,048..4,095; or any non-splittable
    step such as MTP draft rows or misaligned query_start_loc):
    Runs ALL layers via row-split in_proj/out_proj + 2-bank async shared_expert
    on the same 3-bank runtime (zero extra pinned memory).

  - 2-bank 3-site super-pipeline (splittable steps with N >=
    STRIX_NPU_BANKS3_MIN_TOKENS, default 4,096; multi-request capable via
    qwen4.npu._bank_contexts):
    Every one of the 6 NPU chains per layer runs 100% hidden behind independent
    GPU work with zero bank collisions:

  Top-of-layer invariant (layer idx):
    Bank 0 = in_proj(idx, 0) (done or finishing)
    Bank 1 = in_proj(idx, 1) (in flight)
    Bank 2 = FREE

  Step 1 (Bank 0 mixer core + kick out_proj_0):
    wait + assemble in_proj(idx, 0) [Bank 0], retire Bank 0
    mixer_core(idx, 0) on GPU (captures core_out_0 via _CaptureOutProj)
    kick out_proj(idx, 0) chunks onto [Bank 0, Bank 2]

  Step 2 (Bank 1 mixer core + assemble out_proj_0 + kick out_proj_1):
    wait + assemble in_proj(idx, 1) [Bank 1], retire Bank 1
    mixer_core(idx, 1) on GPU (hides out_proj_0 100%; captures core_out_1)
    wait + assemble out_proj(idx, 0) [Banks 0 & 2], retire Banks 0 & 2
    kick out_proj(idx, 1) chunks onto [Bank 0, Bank 2]

  Step 3 (Bank 0 post-attn norm + shared_0 + MoE_0 + assemble out_proj_1 + premix(idx+1, 0)):
    post_attention_layernorm(0) on GPU
    mlp(0): kicks shared(idx, 0) on [Bank 1], routed MoE(0) hides BOTH
            out_proj_1 AND shared(idx, 0) 100%, waits + finishes + retires Bank 1
    wait + assemble out_proj(idx, 1) [Banks 0 & 2], retire Banks 0 & 2
    aux_hidden_state capture for bank 0
    if nxt: premix(0, nxt) -> kick in_proj(idx+1, 0) on [Bank 0]

  Step 4 (Bank 1 post-attn norm + shared_1 + MoE_1 + premix(idx+1, 1)):
    post_attention_layernorm(1) on GPU
    mlp(1): kicks shared(idx, 1) on [Bank 2], routed MoE(1) hides BOTH
            in_proj(idx+1, 0) AND shared(idx, 1) 100%, waits + retires Bank 2
    aux_hidden_state capture for bank 1
    if nxt: premix(1, nxt) -> kick in_proj(idx+1, 1) on [Bank 1]

Works on bf16, FP8 (block-scaled or per-channel), W8A8 (lossless add_layer_i8),
W8A16, and W4A16 (symmetric & AWQ) via qwen3_5.npu's weight extractors.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import time
from typing import ClassVar

import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu, npu_moe
from strix_vllm.models.qwen3_5 import norm as norm_mod
from strix_vllm.models.qwen3_5 import npu as q35
from strix_vllm.models.qwen4 import npu as q4
from strix_vllm.models.qwen4 import unsplit_npu as u4

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "2048")
_BANKS3_MIN_TOKENS = int(os.environ.get("STRIX_NPU_BANKS3_MIN_TOKENS") or "4096")
_OUT_PROJ_MIN_TOKENS = int(os.environ.get("STRIX_NPU_OUT_PROJ_MIN_TOKENS") or "4096")
_ROW_SPLIT = float(os.environ.get("STRIX_NPU_ROW_SPLIT") or "0.46")
_IN_PROJ_ON = os.environ.get("STRIX_NPU_IN_PROJ", "1") not in ("", "0")
_SHARED_ON = os.environ.get("STRIX_NPU_SHARED", "1") not in ("", "0")
_SHARED_DOWN_ON = os.environ.get("STRIX_NPU_SHARED_DOWN", "1") not in ("", "0")
_OUT_PROJ_ON = os.environ.get("STRIX_NPU_OUT_PROJ", "1") not in ("", "0")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
_GPU_ONLY = os.environ.get("STRIX_NPU_GPU_ONLY", "0") != "0"
_DEBUG = os.environ.get("STRIX_NPU_DEBUG", "") not in ("", "0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""

# Disjoint layer-id spaces inside the single GDN_IN runtime (layer_idx < 1000).
_IN_ID = 0
_SHARED_ID = 1000
_OUT0_ID = 2000
_OUT1_ID = 3000
_OUT2_ID = 4000
_SHARED_DOWN_ID = u4._SHARED_DOWN_ID
_OUT_IDS = (_OUT0_ID, _OUT1_ID, _OUT2_ID)

# NpuRuntime supports rows_max + at most kMaxRowVariants (4) smaller variants = 5 total.
# Defaults cover 2k (1024), 4k (2048), 8k (4096), ~8.9k served TTFT (4608), and 16k (8192).
_MAX_SIZES = 5
_DEFAULT_SIZES = "1024,2048,4096,4608,8192"


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.qwen3_5.banks3_npu")


def hadamard_mode(raw: str | None = None) -> int:
    """Parse ``STRIX_NPU_QWEN35_HADAMARD`` (`1`=hadamard128 [default], `2`=rht2_bf16, `0`=off)."""
    return npu.parse_hadamard_mode("STRIX_NPU_QWEN35_HADAMARD", raw, default=1)


def _resolve_sizes() -> tuple[int, ...]:
    raw = os.environ.get("STRIX_NPU_BANKS3_SIZES", "").strip()
    vals = npu.sizes(raw or _DEFAULT_SIZES, var="STRIX_NPU_BANKS3_SIZES")
    if any(v % npu.ROW_GRANULARITY for v in vals):
        raise ValueError(
            f"STRIX_NPU_BANKS3_SIZES: row counts must be multiples of {npu.ROW_GRANULARITY}, got {vals}"
        )
    if len(vals) > _MAX_SIZES:
        _logger().warning(
            "libstrix: STRIX_NPU_BANKS3_SIZES has %d entries (> %d max variants); keeping first %d + max",
            len(vals), _MAX_SIZES, _MAX_SIZES - 1,
        )
        vals = tuple(vals[: _MAX_SIZES - 1]) + (vals[-1],)
    return tuple(vals)


def pick_split(n: int, sizes: tuple[int, ...]) -> tuple[int, int]:
    """(a, prog) for a step of `n` tokens split into [0, a) and [a, n).

    `a` is near n / 2 rounded to a multiple of 64 (GDN FLA_CHUNK_SIZE, also a
    multiple of npu.ROW_GRANULARITY = 16) when n >= 128 so internal GDN
    prefix-cache checkpoints stay 64-token aligned in Bank 1.
    `prog` is the smallest warmed program size >= max(a, n - a) (or sizes[-1]
    when n > 2 * sizes[-1], in which case rows past `prog` run on GPU).
    Both banks share `prog` so the step has zero hardware context switches."""
    g = 64 if n >= 128 else npu.ROW_GRANULARITY
    if n < 2 * npu.ROW_GRANULARITY or not sizes:
        return 0, 0
    a = ((n // 2 + g // 2) // g) * g
    a = max(g, min(n - npu.ROW_GRANULARITY, a))
    need = max(a, n - a)
    for p in sizes:
        if p >= need:
            return a, p
    return a, sizes[-1]


def _checkpoints_bank_compatible(ib, a: int) -> bool:
    """Whether every internal Mamba prefill checkpoint remains 64-token aligned
    (and >= 64) after splitting the step into [0, a) and [a, n)."""
    ckpts = getattr(ib, "mamba_prefill_checkpoints", None)
    if not ckpts:
        return True
    qsl = ib.query_start_loc_np
    for row_map in ckpts.values():
        for req_row, (ckpt_off, _slot) in row_map.items():
            rt0, rt1 = int(qsl[req_row]), int(qsl[req_row + 1])
            if rt0 < a < rt1 and ckpt_off > a - rt0:
                local_off = ckpt_off - (a - rt0)
                if local_off < 64 or (local_off % 64) != 0:
                    return False
    return True


def _linear_spec(mod) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) for a no-bias, TP=1 NPU-loadable linear module."""
    if mod is None:
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None
    return q35._module_spec(mod)


def _linear_n_out(mod) -> int:
    spec = q35._module_spec(mod)
    if spec is not None:
        return int(spec[0])
    return int(mod.weight.shape[0])


def _is_bf16_linear(mod) -> bool:
    w = getattr(mod, "weight", None)
    return (
        w is not None
        and w.dim() == 2
        and w.numel() > 0
        and w.dtype == torch.bfloat16
        and not getattr(mod, "_strix_w8_dropped", False)
    )


def _run_linear_tail(mod, x_tail: torch.Tensor, out_tail: torch.Tensor) -> None:
    """Compute mod(x_tail) into out_tail (in-place mm for bf16, else module call)."""
    if _is_bf16_linear(mod):
        torch.mm(x_tail, mod.weight.t(), out=out_tail)
    else:
        r = mod(x_tail)
        out_tail.copy_(r[0] if isinstance(r, tuple) else r)


def _in_proj_mods(layer, rt_k: int, pitch: int) -> tuple | None:
    """Constituent linears of the layer's input projection, or None."""
    if getattr(layer, "layer_type", "") == "linear_attention":
        m = getattr(layer, "linear_attn", None)
        mods = (getattr(m, "in_proj_qkvz", None), getattr(m, "in_proj_ba", None))
    elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "qkv_proj"):
        mods = (layer.self_attn.qkv_proj,)
    else:
        return None
    specs = [_linear_spec(m) for m in mods]
    if any(s is None for s in specs):
        return None
    if any(s[1] != rt_k for s in specs):
        return None
    if sum(s[0] for s in specs) > pitch:
        return None
    return mods


def _shared_mod(layer, rt_k: int, pitch: int):
    """layer.mlp.shared_expert when its gate_up_proj fits the NPU, else None."""
    mlp = getattr(layer, "mlp", None)
    if mlp is None or getattr(mlp, "tp_size", 1) != 1 or getattr(mlp, "is_sequence_parallel", False):
        return None
    sh = getattr(mlp, "shared_expert", None)
    if sh is None or getattr(sh, "down_proj", None) is None or getattr(sh, "act_fn", None) is None:
        return None
    gu = getattr(sh, "gate_up_proj", None)
    spec = _linear_spec(gu)
    if spec is None or spec[1] != rt_k or spec[0] > pitch:
        return None
    return sh


def _shared_down_spec(sh, pitch: int) -> tuple[int, int] | None:
    """(n_out, k_in) when `sh.down_proj` can run natively on the single-context NPU."""
    dp = getattr(sh, "down_proj", None)
    spec = _linear_spec(dp)
    if spec is None or spec[0] > pitch or not npu.valid_k(spec[1]):
        return None
    return spec[0], spec[1]


def _out_proj_mod(layer, rt_k: int, pitch: int) -> tuple[object, int] | None:
    """(linear_mod, n_chunks) for GDN out_proj / full-attn o_proj, or None."""
    if getattr(layer, "layer_type", "") == "linear_attention":
        mod = getattr(getattr(layer, "linear_attn", None), "out_proj", None)
    else:
        mod = getattr(getattr(layer, "self_attn", None), "o_proj", None)
    spec = _linear_spec(mod)
    if spec is None or spec[0] > pitch:
        return None
    k_in = spec[1]
    if k_in == rt_k:
        return mod, 1
    if k_in == 2 * rt_k:
        return mod, 2
    if 2 * rt_k < k_in <= 3 * rt_k and k_in % 128 == 0:
        return mod, 3
    return None


def plan_layers(
    model,
    rt_k: int | None = None,
    pitch: int | None = None,
    *,
    in_proj: bool | None = None,
    shared: bool | None = None,
    out_proj: bool | None = None,
) -> tuple[list[tuple[int, tuple]], list[tuple[int, object]], list[tuple[int, object, int]]]:
    """Plans NPU offload across all decoder layers of `model`.

    Returns `(in_plan, sh_plan, out_plan)` covering GDN + full-attn `in_proj`,
    MoE `shared_expert.gate_up_proj`, and GDN/full-attn multi-chunk `out_proj`."""
    k = int(model.config.hidden_size) if rt_k is None else int(rt_k)
    p = int(npu.pitch(npu.GDN_IN)) if pitch is None else int(pitch)
    use_in = _IN_PROJ_ON if in_proj is None else in_proj
    use_sh = _SHARED_ON if shared is None else shared
    use_out = _OUT_PROJ_ON if out_proj is None else out_proj

    in_plan: list[tuple[int, tuple]] = []
    sh_plan: list[tuple[int, object]] = []
    out_plan: list[tuple[int, object, int]] = []
    for idx, layer in enumerate(model.layers):
        if use_in:
            mods = _in_proj_mods(layer, k, p)
            if mods is not None:
                in_plan.append((idx, mods))
        if use_sh:
            sh = _shared_mod(layer, k, p)
            if sh is not None:
                sh_plan.append((idx, sh))
        if use_out:
            got = _out_proj_mod(layer, k, p)
            if got is not None:
                out_plan.append((idx, got[0], got[1]))
    return in_plan, sh_plan, out_plan


def _pack_mods_weight(
    mods: tuple, *, had_mode: int = 0
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused bf16 weight or lossless (codes_i8, scales_f32) for 1+ modules with K == rt_k.

    When `had_mode == 1`, baked `_strix_hadamard128` weights stay in H128 space
    (zero load-time rotation) while un-rotated sibling weights (e.g. BF16
    `in_proj_ba`) are rotated into H128 space once before concatenation."""
    keep_h128 = had_mode == 1
    parts = [q35._module_npu_weight(m, keep_h128=keep_h128) for m in mods]
    if any(p is None for p in parts):
        raise RuntimeError(f"failed to extract NPU weight for {[type(m).__name__ for m in mods]}")
    if len(parts) == 1:
        w = parts[0]
    elif all(not isinstance(p, tuple) for p in parts):
        w = torch.cat(parts, dim=0)
    else:
        w = q35._cat_i8_parts(parts)
    return npu.rotate_weight(w, 2) if had_mode >= 2 else w


def _chunk_weight(
    mod, chunk: int, rt_k: int, *, had_mode: int = 0
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """K-slice [:, chunk*rt_k : min(k_in, (chunk+1)*rt_k)] as native K (when exact
    or `npu.valid_k(rem)`) or zero-padded to rt_k otherwise."""
    keep_h128 = had_mode == 1
    if _is_bf16_linear(mod):
        w = mod.weight.detach()
        lo = chunk * rt_k
        hi = min(int(w.shape[1]), (chunk + 1) * rt_k)
        rem = hi - lo
        pad = 0 if (rem == rt_k or npu.valid_k(rem)) else (rt_k - rem)
        sub = w[:, lo:hi].contiguous()
        if pad > 0:
            sub = F.pad(sub, (0, pad))
        return npu.rotate_weight(sub, had_mode) if had_mode > 0 else sub
    w = q35._module_npu_weight(mod, keep_h128=keep_h128)
    if w is None:
        raise RuntimeError(f"failed to extract NPU out_proj weight for {type(mod).__name__}")
    if isinstance(w, tuple):
        codes, scales = w
        if codes.dtype == torch.uint8:
            codes = codes.contiguous().bitwise_xor(0x80).view(torch.int8)
        lo = chunk * rt_k
        hi = min(int(codes.shape[1]), (chunk + 1) * rt_k)
        rem = hi - lo
        pad = 0 if (rem == rt_k or npu.valid_k(rem)) else (rt_k - rem)
        c = codes[:, lo:hi].contiguous()
        out = (F.pad(c, (0, pad)) if pad > 0 else c), scales
        return npu.rotate_weight(out, 2) if had_mode >= 2 else out
    lo = chunk * rt_k
    hi = min(int(w.shape[1]), (chunk + 1) * rt_k)
    rem = hi - lo
    pad = 0 if (rem == rt_k or npu.valid_k(rem)) else (rt_k - rem)
    sub = w[:, lo:hi].contiguous()
    if pad > 0:
        sub = F.pad(sub, (0, pad))
    return npu.rotate_weight(sub, 2) if had_mode >= 2 else sub


def _apply_norm(mod, x: torch.Tensor, residual: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Gemma RMSNorm (`strix::gemma_rmsnorm_bf16` when eligible, else
    `forward_reduced` / `mod`), supporting both amd.model.Qwen3_5RMSNorm and
    vLLM's GemmaRMSNorm (MiniCPM-V-4.7)."""
    if (
        not disabled(norm_mod.NAME)
        and hasattr(torch.ops.strix, "gemma_rmsnorm_bf16")
        and x.is_cuda
        and not getattr(mod, "reduce_inputs", False)
    ):
        w = getattr(mod, "weight", None)
        eps = getattr(mod, "variance_epsilon", None)
        if w is not None and eps is not None:
            n = x.shape[-1]
            x2 = x.reshape(-1, n)
            if norm_mod.takes(x2, w):
                if residual is None:
                    out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
                    torch.ops.strix.gemma_rmsnorm_bf16(out, x2, w, float(eps))
                    return out.reshape(x.shape), x
                r2 = residual.reshape(-1, n)
                if (
                    r2.shape == x2.shape
                    and r2.dtype == x2.dtype
                    and r2.stride(1) == 1
                    and r2.stride(0) % 8 == 0
                    and r2.data_ptr() % 16 == 0
                ):
                    out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
                    res_out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
                    torch.ops.strix.gemma_rmsnorm_bf16(out, x2, w, float(eps), r2, res_out)
                    return out.reshape(x.shape), res_out.reshape(x.shape)
    if hasattr(mod, "forward_reduced"):
        return mod.forward_reduced(x, residual)
    if residual is None:
        return mod(x), x
    return mod(x, residual)


class _State:
    rt = None
    group_in = None     # 1-chunk NpuGroup for fused 2-dest in_proj epilogue
    group_out2 = None   # 2-chunk (banks 0,2) or 3-chunk (banks 0,2,3) NpuGroup for fused out_proj epilogue
    k = 2048
    n_banks = 3
    out_banks: ClassVar[tuple[int, ...]] = (0, 2)
    out_pad_buf: torch.Tensor | None = None
    out_pad_rem = 0
    hadamard = 0
    rot_buf: torch.Tensor | None = None
    failed = False
    sizes: ClassVar[tuple[int, ...]] = ()
    wake_lid: int | None = None
    wake_x: torch.Tensor | None = None
    in_layers: ClassVar[dict[int, tuple]] = {}      # idx -> tuple of linears
    shared_layers: ClassVar[dict[int, tuple]] = {}  # idx -> (sh_mod, n_out, is_bf16)
    shared_down_layers: ClassVar[dict[int, tuple[int, int]]] = {}  # idx -> (dn_out, dn_k)
    out_layers: ClassVar[dict[int, tuple]] = {}     # idx -> (linear_mod, n_chunks, is_bf16)
    shared_down_bank = -1
    shared_down_banks_unsplit: ClassVar[tuple[int, ...]] = ()
    side_stream: torch.cuda.Stream | None = None
    shared_rot_buf: torch.Tensor | None = None
    shared_down_rot_buf: torch.Tensor | None = None
    moe_bank = -1
    moe_e_npu = 0
    moe_is_h128 = False
    moe_max_frac = 0.0


def _runtime(model):
    """Opens the single GDN_IN 3-bank NPU runtime on first long step (vLLM's
    startup profile run, so pinned memory is counted before KV cache sizing)."""
    if _State.rt is not None or _State.failed:
        return _State.rt
    log = _logger()
    rt = None
    try:
        why = npu.util_blocks()
        if why:
            raise RuntimeError(why)
        sizes = _resolve_sizes()
        rows_max = sizes[-1]

        rt_k = int(model.config.hidden_size)
        if not npu.valid_k(rt_k):
            raise RuntimeError(f"hidden_size={rt_k} is not a native NPU K width")
        pitch = int(npu.pitch(npu.GDN_IN))

        in_plan, sh_plan, out_plan = plan_layers(model, rt_k, pitch)
        if not in_plan and not sh_plan and not out_plan:
            raise RuntimeError(f"no supported K={rt_k} projections for qwen3_5 banks3 NPU offload")

        sh_down_plan: list[tuple[int, object, int, int]] = []
        if _SHARED_DOWN_ON:
            for idx, sh in sh_plan:
                dp_sp = _shared_down_spec(sh, pitch)
                if dp_sp is not None:
                    sh_down_plan.append((idx, sh, dp_sp[0], dp_sp[1]))

        budget = npu.budget_bytes()
        if budget is not None:
            est_banks = 4 if max((nh for _, _, nh in out_plan), default=0) >= 3 else 3
            if sh_down_plan:
                est_banks += 1
            arena_est = npu.estimate_arena_bytes(rows_max, rt_k, est_banks, (npu.GDN_IN,))
            cands: list[npu.NpuSiteCandidate] = []
            for idx, mods in in_plan:
                n_live = sum(_linear_n_out(m) for m in mods)
                cands.append(
                    npu.NpuSiteCandidate(
                        site_id=f"in:{idx}",
                        group="in_proj",
                        layer_idx=idx,
                        pinned_bytes=npu.estimate_panel_bytes(n_live, rt_k),
                        flops=2.0 * float(n_live) * float(rt_k),
                        priority=npu.SITE_PRIORITY["in_proj"],
                    )
                )
            for idx, sh in sh_plan:
                n_live = _linear_n_out(sh.gate_up_proj)
                cands.append(
                    npu.NpuSiteCandidate(
                        site_id=f"sh:{idx}",
                        group="shared",
                        layer_idx=idx,
                        pinned_bytes=npu.estimate_panel_bytes(n_live, rt_k),
                        flops=2.0 * float(n_live) * float(rt_k),
                        priority=npu.SITE_PRIORITY["shared"],
                    )
                )
            for idx, _sh, dn_out, dn_k in sh_down_plan:
                cands.append(
                    npu.NpuSiteCandidate(
                        site_id=f"shd:{idx}",
                        group="shared_down",
                        layer_idx=idx,
                        pinned_bytes=npu.estimate_panel_bytes(dn_out, dn_k),
                        flops=2.0 * float(dn_out) * float(dn_k),
                        priority=npu.SITE_PRIORITY["shared_down"],
                    )
                )
            for idx, mod, n_chunks in out_plan:
                sp = _linear_spec(mod)
                n_live = sp[0] if sp is not None else _linear_n_out(mod)
                k_in = sp[1] if sp is not None else n_chunks * rt_k
                chunk_ks = []
                for c in range(n_chunks):
                    rem = min(k_in, (c + 1) * rt_k) - c * rt_k
                    chunk_ks.append(rem if (rem == rt_k or npu.valid_k(rem)) else rt_k)
                cands.append(
                    npu.NpuSiteCandidate(
                        site_id=f"out:{idx}",
                        group="out_proj",
                        layer_idx=idx,
                        pinned_bytes=npu.estimate_panel_bytes(n_live, chunk_ks),
                        flops=2.0 * float(n_live) * float(k_in),
                        priority=npu.SITE_PRIORITY["out_proj"],
                    )
                )
            kept, est_bytes = npu.select_sites_under_budget(cands, budget, arena_bytes=arena_est)
            kept_ids = {c.site_id for c in kept}
            in_plan = [e for e in in_plan if f"in:{e[0]}" in kept_ids]
            sh_plan = [e for e in sh_plan if f"sh:{e[0]}" in kept_ids]
            kept_sh_idx = {e[0] for e in sh_plan}
            sh_down_plan = [
                e for e in sh_down_plan if f"shd:{e[0]}" in kept_ids and e[0] in kept_sh_idx
            ]
            out_plan = [e for e in out_plan if f"out:{e[0]}" in kept_ids]
            if not in_plan and not sh_plan and not out_plan:
                raise RuntimeError(
                    f"STRIX_NPU_BUDGET_GB={budget / 2**30:.2f} too small for qwen3_5 banks3 arenas + 1 site"
                )
            log.info(
                "libstrix: npu budget %.2f GiB (Qwen3.5 banks3): kept %d in_proj, %d shared, "
                "%d shared_down, %d out_proj (~%.2f GiB est pinned)",
                budget / 2**30, len(in_plan), len(sh_plan), len(sh_down_plan), len(out_plan),
                est_bytes / 2**30,
            )

        had_mode = npu.resolve_hadamard(hadamard_mode(), rt_k)
        site_l1 = {"in_proj": 0.0, "shared": 0.0, "shared_down": 0.0, "out_proj": 0.0}
        first_lid: int | None = None

        def entries():
            nonlocal first_lid
            # Stream one weight at a time so the startup profile run's peak GPU
            # memory does not hold copies of all layers simultaneously.
            for idx, mods in in_plan:
                w = _pack_mods_weight(mods, had_mode=had_mode)
                site_l1["in_proj"] = max(site_l1["in_proj"], u4._weight_max_l1(w))
                lid = _IN_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, sh in sh_plan:
                w = _pack_mods_weight((sh.gate_up_proj,), had_mode=had_mode)
                site_l1["shared"] = max(site_l1["shared"], u4._weight_max_l1(w))
                lid = _SHARED_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, sh, _dn_out, _dn_k in sh_down_plan:
                w = _pack_mods_weight((sh.down_proj,), had_mode=had_mode)
                site_l1["shared_down"] = max(site_l1["shared_down"], u4._weight_max_l1(w))
                lid = _SHARED_DOWN_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, mod, n_chunks in out_plan:
                for c in range(n_chunks):
                    w = _chunk_weight(mod, c, rt_k, had_mode=had_mode)
                    site_l1["out_proj"] = max(site_l1["out_proj"], u4._weight_max_l1(w))
                    lid = _OUT_IDS[c] + idx
                    if first_lid is None:
                        first_lid = lid
                    yield lid, npu.GDN_IN, w

        max_out_chunks = max((nh for _, _, nh in out_plan), default=0)
        n_banks = 4 if max_out_chunks >= 3 else 3
        out_banks: tuple[int, ...] = (0, 2, 3) if n_banks == 4 else (0, 2)
        # Disjoint bank for async `shared_down` so `rt.prepare_bank` never
        # blocks the host CPU thread awaiting `shared_gate_up` before routed
        # MoE launches on GPU.
        shared_down_bank = -1
        shared_down_banks_unsplit: tuple[int, ...] = ()
        if sh_down_plan:
            shared_down_bank = n_banks
            n_banks += 1
            shared_down_banks_unsplit = (2, shared_down_bank)

        # Optional Stage 3B grouped-MoE w13 offload (`STRIX_ENABLE=npu_moe`).
        moe_plan: list[tuple[int, object]] = []
        moe_e_npu = 0
        moe_bank = -1
        moe_is_h128 = False
        moe_max_frac = 0.0
        moe_entries = None
        moe_arenas = None
        if npu_moe.enabled():
            for idx, layer in enumerate(model.layers):
                mlp = getattr(layer, "mlp", None)
                ex = npu_moe.find_routed_experts(getattr(mlp, "experts", None))
                if ex is None:
                    continue
                w13 = getattr(ex, "w13_weight", None)
                if w13 is None:
                    w13 = getattr(ex, "w13_weight_packed", None)
                if w13 is None or w13.ndim != 3:
                    continue
                k_in = (
                    int(w13.shape[2]) * 2
                    if w13.dtype == torch.uint8
                    else int(w13.shape[2]) * 8
                    if w13.dtype == torch.int32
                    else int(w13.shape[2])
                )
                if k_in == rt_k:
                    moe_plan.append((idx, ex))
            if moe_plan:
                w0 = getattr(moe_plan[0][1], "w13_weight", None)
                if w0 is None:
                    w0 = moe_plan[0][1].w13_weight_packed
                total_e = int(w0.shape[0])
                moe_e_npu = npu_moe.num_experts(total_e, min(total_e, 64))
                if moe_e_npu > 0:
                    moe_is_h128 = npu_moe._find_experts_flags(moe_plan[0][1])[0]
                    moe_max_frac = npu_moe.max_row_frac(0.28)
                    moe_bank = n_banks
                    n_banks += 1
                    moe_arenas = (96 << 20, 64 << 20)

                    def _moe_entries():
                        for idx, ex in moe_plan:
                            for e in range(moe_e_npu):
                                yield idx, e, npu_moe.extract_expert_w13(
                                    ex, e, rt_k, had_mode
                                )

                    moe_entries = _moe_entries()

        rt = npu.NpuRuntime.open(
            rows_max,
            entries(),
            npu.pci(),
            banks=n_banks,
            keepalive_ms=_KEEPALIVE_MS,
            k=rt_k,
            moe_experts=moe_entries,
            moe_arenas=moe_arenas,
        )
        group_in = torch.classes.strix.NpuGroup(
            [rt.c_rt], [0], [1], [0], [0], "vllm.strix_vllm.models.qwen3_5.banks3_npu", False, _DEBUG,
        )
        group_in.set_fused(npu.fused_epilogue(), False)

        # Multi-chunk out_proj runs chunks on out_banks (0 & 2 for 2-chunk, 0, 2 & 3 for 3-chunk).
        group_out2 = None
        if max_out_chunks >= 2:
            nc = max_out_chunks
            group_out2 = torch.classes.strix.NpuGroup(
                [rt.c_rt] * nc,
                list(_OUT_IDS[:nc]),
                [n_banks] * nc,
                list(out_banks[:nc]),
                [c * rt_k for c in range(nc)],
                "vllm.strix_vllm.models.qwen3_5.banks3_npu",
                False,
                _DEBUG,
            )
            group_out2.set_fused(npu.fused_epilogue(), False)

        # Warm every program size on all n_banks once so all hardware contexts
        # exist before the first request.
        assert first_lid is not None
        group_in.warm_rows_shape_bank(list(sizes), [npu.GDN_IN], [first_lid], n_banks)
        npu.reserve_for_kv_sizing(rt.pinned_bytes)
        u4._ensure_moe_output_alias()

        rems = {
            spec[1] % rt_k
            for _, mod, _ in out_plan
            for spec in (_linear_spec(mod),)
            if spec is not None and spec[1] % rt_k != 0 and not npu.valid_k(spec[1] % rt_k)
        }
        out_pad_buf = (
            torch.zeros((rows_max, rt.k), dtype=torch.bfloat16, device="cuda") if rems else None
        )
        out_pad_rem = next(iter(rems)) if len(rems) == 1 else 0

        wake_lid = (_SHARED_ID + sh_plan[0][0]) if sh_plan else first_lid
        wake_x = torch.zeros((npu.ROW_GRANULARITY, rt.k), dtype=torch.bfloat16, device="cuda")

        _State.rt = rt
        _State.group_in = group_in
        _State.group_out2 = group_out2
        _State.k = rt.k
        _State.n_banks = n_banks
        _State.out_banks = out_banks
        _State.out_pad_buf = out_pad_buf
        _State.out_pad_rem = out_pad_rem
        _State.hadamard = had_mode
        _State.rot_buf = (
            torch.empty((rows_max, rt.k), dtype=torch.bfloat16, device="cuda")
            if had_mode > 0
            else None
        )
        _State.shared_down_bank = shared_down_bank
        _State.shared_down_banks_unsplit = shared_down_banks_unsplit
        if sh_down_plan:
            max_dn_k = max(dn_k for _, _, _, dn_k in sh_down_plan)
            _State.side_stream = torch.cuda.Stream(priority=-1)
            _State.shared_rot_buf = (
                torch.empty((rows_max, rt.k), dtype=torch.bfloat16, device="cuda")
                if had_mode > 0
                else None
            )
            _State.shared_down_rot_buf = (
                torch.empty((rows_max, max_dn_k), dtype=torch.bfloat16, device="cuda")
                if had_mode >= 2
                else None
            )
        else:
            _State.side_stream = None
            _State.shared_rot_buf = None
            _State.shared_down_rot_buf = None
        _State.sizes = sizes
        _State.wake_lid = wake_lid
        _State.wake_x = wake_x
        _State.in_layers = {idx: mods for idx, mods in in_plan}
        _State.shared_layers = {
            idx: (sh, _linear_n_out(sh.gate_up_proj), _is_bf16_linear(sh.gate_up_proj))
            for idx, sh in sh_plan
        }
        _State.shared_down_layers = {
            idx: (dn_out, dn_k) for idx, _sh, dn_out, dn_k in sh_down_plan
        }
        _State.out_layers = {
            idx: (mod, nh, _is_bf16_linear(mod))
            for idx, mod, nh in out_plan
        }
        _State.moe_bank = moe_bank
        _State.moe_e_npu = moe_e_npu
        _State.moe_is_h128 = moe_is_h128
        _State.moe_max_frac = moe_max_frac

        sh_str = []
        for name, l1 in site_l1.items():
            if l1 > 0:
                sh_str.append(f"{name}={npu.shift_for(127.0 * l1)}")
        lshifts = sorted({rt.shift_of(lid, npu.GDN_IN) for lid, sh in rt.live if sh == npu.GDN_IN})
        actual_shift = (
            f"{lshifts[0]}..{lshifts[-1]}"
            if len(lshifts) > 1
            else str(lshifts[0] if lshifts else rt.shift.get(npu.GDN_IN, -1))
        )
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        moe_msg = (
            f", moe_w13={len(moe_plan)}x{moe_e_npu} (bank {moe_bank}, max_frac={moe_max_frac:.2f})"
            if moe_e_npu > 0
            else ""
        )
        sd_msg = (
            f", {len(_State.shared_down_layers)} shared_down (K={sh_down_plan[0][3]}, bank {shared_down_bank})"
            if sh_down_plan
            else ""
        )
        log.info(
            "libstrix: npu prefill on (Qwen3.5 banks3, K=%d, %d banks, 2-bank from %d tokens): "
            "%d in_proj, %d shared%s, %d out_proj%s, sizes %s, from %d tokens, "
            "shift gdn_in=%s (%s), hadamard=%d, %.2f GiB pinned, keep-alive %s",
            rt.k, n_banks, _BANKS3_MIN_TOKENS, len(_State.in_layers), len(_State.shared_layers),
            sd_msg, len(_State.out_layers), moe_msg, ",".join(map(str, sizes)), _MIN_TOKENS, actual_shift,
            ", ".join(sh_str) or "none", had_mode, rt.pinned_bytes / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        _State.rt = _State.group_in = _State.group_out2 = _State.out_pad_buf = _State.rot_buf = None
        _State.shared_rot_buf = _State.shared_down_rot_buf = _State.side_stream = None
        _State.shared_down_bank = -1
        _State.out_pad_rem = 0
        log.warning("libstrix: npu prefill off (Qwen3.5 banks3): %s", e)
        npu.close_quietly(rt)
    return _State.rt


def _kick_tracked(
    live_banks: dict[int, int],
    lid: int,
    x: torch.Tensor,
    bank: int,
    prog: int,
    *,
    rotate: bool = True,
) -> int:
    x_in = (
        npu.rotate_bf16(x, _State.hadamard, out=_State.rot_buf)
        if rotate and _State.hadamard
        else x
    )
    seq = _State.rt.kick(lid, npu.GDN_IN, x_in, bank, prog)
    live_banks[bank] = seq
    return seq


def _retire_tracked(live_banks: dict[int, int], seq: int, bank: int) -> None:
    live_banks.pop(bank, None)
    _State.rt.retire(seq, bank)


def _abort_live_banks(live_banks: dict[int, int]) -> None:
    rt = _State.rt
    if rt is None or not live_banks:
        live_banks.clear()
        return
    for bank, seq in list(live_banks.items()):
        try:
            rt.wait(seq, bank)
            rt.retire(seq, bank)
        except Exception:  # noqa: BLE001
            pass
    live_banks.clear()


class _CaptureOutProj(torch.nn.Module):
    """Zero-cost stand-in for GDN out_proj / attention o_proj.

    Both QwenGatedDeltaNetAttention and Qwen3NextAttention return `output`
    immediately after `output, _ = self.out_proj(x)` / `self.o_proj(x)`.
    Having no `quant_method` also ensures Qwen3NextAttention keeps `attn_output`
    in BF16 for NPU packing rather than pre-quantizing to FP8."""

    def __init__(self) -> None:
        super().__init__()
        self.captured: torch.Tensor | None = None

    def forward(self, x):
        self.captured = x
        t = x if isinstance(x, torch.Tensor) else x.data
        return t.new_empty((0,)), None


def _assemble_in_proj(
    idx: int,
    sub_bank: int,
    mods: tuple,
    x: torch.Tensor,
    seq: int,
    npu_bank: int,
    k_b: int,
    ev0,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> tuple[torch.Tensor, ...]:
    """Wait + epilogue for a bank's in_proj, retiring `npu_bank` immediately."""
    rt = _State.rt
    m = x.shape[0]
    waited = False
    try:
        outs = [torch.empty((m, _linear_n_out(mod)), dtype=x.dtype, device=x.device) for mod in mods]
        if k_b < m:
            x_tail = x[k_b:]
            for out, mod in zip(outs, mods):
                _run_linear_tail(mod, x_tail, out[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, npu_bank)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        if len(mods) >= 2 and _State.group_in.fused():
            _State.group_in.assemble_qwen4_into(idx, npu.GDN_IN, seq, npu_bank, k_b, outs)
            waited = True
        else:
            dests = []
            col = 0
            for out in outs:
                width = out.shape[1]
                dests.append((out[:k_b], col, width))
                col += width
            rt.result_into(seq, dests, npu_bank, accumulate=False, wait=(stats_sites is None))
            waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        live_banks.pop(npu_bank, None)
        u4._abort_bank(rt, seq, npu_bank, waited=waited)
        raise
    _retire_tracked(live_banks, seq, npu_bank)
    if stats_sites is not None:
        stats_sites.append(("in_proj", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))
    return tuple(outs)


def _run_mixer_core(
    layer,
    normed: torch.Tensor,
    positions: torch.Tensor,
    given: tuple[torch.Tensor, ...] | None,
    capture_out: bool,
) -> tuple[torch.Tensor | None, bool]:
    """Runs GDN or full attention with optional NPU `given` in_proj and
    optional `_CaptureOutProj` interception of out_proj / o_proj."""
    cap = _CaptureOutProj() if capture_out else None

    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        saved_in = (m.in_proj_qkvz, m.in_proj_ba) if given is not None else None
        saved_out = m.out_proj if cap is not None else None
        if given is not None:
            m.in_proj_qkvz, m.in_proj_ba = q4._Given(), q4._Given()
            m.in_proj_qkvz.out, m.in_proj_ba.out = given
        if cap is not None:
            m.out_proj = cap
        try:
            res = m(hidden_states=normed)
        finally:
            if saved_in is not None:
                m.in_proj_qkvz, m.in_proj_ba = saved_in
            if saved_out is not None:
                m.out_proj = saved_out
        if cap is not None and cap.captured is not None:
            return cap.captured, True
        return res, False

    a = layer.self_attn
    saved_in = a.qkv_proj if given is not None else None
    saved_out = a.o_proj if cap is not None else None
    if given is not None:
        a.qkv_proj = q4._Given()
        a.qkv_proj.out = given[0]
    if cap is not None:
        a.o_proj = cap
    try:
        res = a(hidden_states=normed, positions=positions)
    finally:
        if saved_in is not None:
            a.qkv_proj = saved_in
        if saved_out is not None:
            a.o_proj = saved_out
    if cap is not None and cap.captured is not None:
        return cap.captured, True
    return res, False


def _kick_out_proj(
    idx: int,
    out_info: tuple,
    core_out,
    prog: int,
    live_banks: dict[int, int],
    stats_sites: list | None,
) -> tuple[torch.Tensor | None, tuple | None]:
    """Kicks out_proj / o_proj onto Bank 0 (1-chunk), Banks 0 & 2 (2-chunk),
    or Banks 0, 2 & 3 (3-chunk)."""
    rt = _State.rt
    orig_mod, n_chunks, is_bf16 = out_info
    spec = _linear_spec(orig_mod)
    k_need = spec[1] if spec is not None else n_chunks * rt.k
    if (
        not isinstance(core_out, torch.Tensor)
        or core_out.dim() != 2
        or core_out.shape[1] != k_need
        or core_out.dtype != torch.bfloat16
        or not core_out.is_cuda
        or prog <= 0
    ):
        r = orig_mod(core_out)
        return (r[0] if isinstance(r, tuple) else r), None
    if core_out.stride(1) != 1:
        core_out = core_out.contiguous()
    m = core_out.shape[0]
    k_b = min(m, prog)
    seqs_and_banks: list[tuple[int, int]] = []
    for c in range(n_chunks):
        bank = _State.out_banks[c]
        xc = u4._chunk_x(core_out, k_b, c, rt.k, _State.out_pad_buf, _State.out_pad_rem)
        seq = _kick_tracked(live_banks, _OUT_IDS[c] + idx, xc, bank, prog)
        seqs_and_banks.append((seq, bank))
    ev0 = u4._record_event() if stats_sites is not None else None
    return None, (tuple(seqs_and_banks), core_out, orig_mod, is_bf16, k_b, ev0)


def _assemble_out_proj(
    idx: int,
    sub_bank: int,
    pending: tuple,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> torch.Tensor:
    """Waits + runs fused epilogue for out_proj / o_proj and retires its NPU banks."""
    rt = _State.rt
    seqs_and_banks, core_out, orig_mod, is_bf16, k_b, ev0 = pending
    m = core_out.shape[0]
    n_out = _linear_n_out(orig_mod)

    if (
        len(seqs_and_banks) >= 2
        and stats_sites is None
        and _State.group_out2 is not None
        and _State.group_out2.size() == len(seqs_and_banks)
        and _State.group_out2.fused()
    ):
        seqs = [seq for seq, _ in seqs_and_banks]
        if is_bf16:
            out = _State.group_out2.assemble_q35([orig_mod.weight], core_out, k_b, seqs, 0)[0]
        else:
            out = torch.empty((m, n_out), dtype=core_out.dtype, device=core_out.device)
            if k_b < m:
                _run_linear_tail(orig_mod, core_out[k_b:], out[k_b:])
            out = _State.group_out2.assemble_q35_into(k_b, seqs, 0, [out])[0]
        for _seq, bank in seqs_and_banks:
            live_banks.pop(bank, None)
        return out

    waited_banks: set[int] = set()
    try:
        out = torch.empty((m, n_out), dtype=core_out.dtype, device=core_out.device)
        if k_b < m:
            _run_linear_tail(orig_mod, core_out[k_b:], out[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        for seq, bank in seqs_and_banks:
            rt.wait(seq, bank)
            waited_banks.add(bank)
        ev2 = u4._record_event() if stats_sites is not None else None
        for i, (seq, bank) in enumerate(seqs_and_banks):
            rt.result_into(seq, [(out[:k_b], 0, n_out)], bank, accumulate=(i > 0), wait=False)
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        for seq, bank in seqs_and_banks:
            live_banks.pop(bank, None)
            u4._abort_bank(rt, seq, bank, waited=(bank in waited_banks))
        raise
    for seq, bank in seqs_and_banks:
        _retire_tracked(live_banks, seq, bank)
    if stats_sites is not None:
        stats_sites.append(("out_proj", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))
    return out


def _finish_shared_one_bank(
    idx: int,
    sub_bank: int,
    sh,
    n_out: int,
    x: torch.Tensor,
    seq: int,
    npu_bank: int,
    k_b: int,
    ev0,
    stats_sites: list | None,
    live_banks: dict[int, int],
    apply_gate: bool = True,
) -> torch.Tensor:
    """Finish shared_expert on a single pinned NPU bank after routed MoE."""
    rt = _State.rt
    m = x.shape[0]
    waited = False
    try:
        gate_up = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
        if k_b < m:
            _run_linear_tail(sh.gate_up_proj, x[k_b:], gate_up[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, npu_bank)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        rt.result_into(
            seq, [(gate_up[:k_b], 0, n_out)], npu_bank, accumulate=False, wait=(stats_sites is None)
        )
        waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        live_banks.pop(npu_bank, None)
        u4._abort_bank(rt, seq, npu_bank, waited=waited)
        raise
    _retire_tracked(live_banks, seq, npu_bank)
    if stats_sites is not None:
        stats_sites.append(("shared", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))

    out = u4._shared_act(sh, gate_up)
    out, _ = sh.down_proj(out)
    if apply_gate and getattr(sh, "expert_gate", None) is not None:
        out = F.sigmoid(sh.expert_gate(x)[0]) * out
    return out


class _NpuSharedExpertsPinned(torch.nn.Module):
    """Proxy for MoERunner._shared_experts pinned to ONE specific NPU bank
    (bank 1 in Step 3, bank 2 in Step 4) so it can never collide with in_proj
    on bank 0."""

    def __init__(
        self,
        orig,
        idx: int,
        sub_bank: int,
        sh,
        n_out: int,
        npu_bank: int,
        prog: int,
        stats_sites: list | None,
        live_banks: dict[int, int],
    ):
        super().__init__()
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_sh", sh)
        self._idx = idx
        self._sub_bank = sub_bank
        self._n_out = n_out
        self._npu_bank = npu_bank
        self._prog = prog
        self._stats_sites = stats_sites
        self._live_banks = live_banks
        self._seq: int | None = None
        self._k_b = 0
        self._x: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        self._ev0 = None
        self._active = False

    def maybe_forward_async(self, shared_experts_input: torch.Tensor | None) -> bool:
        rt = _State.rt
        if (
            shared_experts_input is None
            or shared_experts_input.shape[0] == 0
            or not u4._rows_ok(shared_experts_input, rt.k)
        ):
            self._active = False
            return self._orig.maybe_forward_async(shared_experts_input)
        m = shared_experts_input.shape[0]
        k_b = min(m, self._prog)
        self._seq = _kick_tracked(
            self._live_banks, _SHARED_ID + self._idx, shared_experts_input[:k_b], self._npu_bank, self._prog
        )
        self._k_b = k_b
        self._x = shared_experts_input
        self._ev0 = u4._record_event() if self._stats_sites is not None else None
        self._active = True
        return True

    def forward(self, shared_experts_input: torch.Tensor, order) -> None:
        if self._active:
            return None
        return self._orig(shared_experts_input, order)

    def wait(self) -> None:
        if not self._active:
            self._orig.wait()
            return
        x, self._x = self._x, None
        seq, self._seq = self._seq, None
        assert x is not None and seq is not None
        self._out = _finish_shared_one_bank(
            self._idx, self._sub_bank, self._sh, self._n_out, x, seq,
            self._npu_bank, self._k_b, self._ev0, self._stats_sites, self._live_banks,
        )

    @property
    def output(self) -> torch.Tensor:
        if self._active:
            out, self._out = self._out, None
            self._active = False
            assert out is not None
            return out
        return self._orig.output

    def abort(self) -> None:
        seq, self._seq = self._seq, None
        if seq is not None:
            rt = _State.rt
            self._live_banks.pop(self._npu_bank, None)
            if rt is not None:
                try:
                    rt.wait(seq, self._npu_bank)
                    rt.retire(seq, self._npu_bank)
                except Exception:  # noqa: BLE001
                    pass
        self._x = None
        self._out = None
        self._active = False


def _enter_moe_npu(idx: int):
    if _State.moe_e_npu > 0 and _State.moe_bank >= 0 and idx in _State.rt.moe_pitch:
        return npu_moe.set_active(
            npu_moe.ActiveMoe(
                rt=_State.rt,
                group_id=idx,
                bank=_State.moe_bank,
                side_stream=None,
                hadamard=_State.hadamard,
                is_h128=_State.moe_is_h128,
                e_npu=_State.moe_e_npu,
                min_tokens=npu_moe.min_tokens(),
                max_row_frac=_State.moe_max_frac,
            )
        )
    return None


def _launch_async_shared_chain_pinned(
    idx: int,
    sh,
    n_out: int,
    dn_out: int,
    x: torch.Tensor,
    npu_bank: int,
    prog: int,
) -> tuple[torch.Tensor, torch.cuda.Event] | None:
    side = _State.side_stream
    dn_bank = _State.shared_down_bank
    m = int(x.shape[0])
    if side is None or dn_bank < 0 or _State.moe_e_npu > 0 or m <= 0 or m > prog:
        return None
    rt = _State.rt
    cur = torch.cuda.current_stream()
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    x.record_stream(side)
    shared_down = torch.empty((m, dn_out), dtype=x.dtype, device=x.device)
    shared_down.record_stream(side)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        x_gu = (
            npu.rotate_bf16(x, _State.hadamard, out=_State.shared_rot_buf)
            if _State.hadamard
            else x
        )
        seq_gu = rt.kick(_SHARED_ID + idx, npu.GDN_IN, x_gu, npu_bank, prog)
        waited_gu = False
        try:
            gate_up = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
            rt.result_into(seq_gu, [(gate_up, 0, n_out)], npu_bank, accumulate=False, wait=True)
            waited_gu = True
        except BaseException:
            u4._abort_bank(rt, seq_gu, npu_bank, waited=waited_gu)
            raise
        rt.retire(seq_gu, npu_bank)
        act = u4._shared_act_for_npu(sh, gate_up, _State.hadamard, _State.shared_down_rot_buf)
        if act is None:
            shared_down.copy_(u4._run_shared_act_down(sh, gate_up))
            ev_done.record(side)
            return shared_down, ev_done
        seq_dn = rt.kick(_SHARED_DOWN_ID + idx, npu.GDN_IN, act, dn_bank, prog)
        waited_dn = False
        try:
            rt.result_into(seq_dn, [(shared_down, 0, dn_out)], dn_bank, accumulate=False, wait=True)
            waited_dn = True
        except BaseException:
            u4._abort_bank(rt, seq_dn, dn_bank, waited=waited_dn)
            raise
        rt.retire(seq_dn, dn_bank)
        ev_done.record(side)
    return shared_down, ev_done


def _launch_async_shared_chain_unsplit(
    idx: int,
    sh,
    n_out: int,
    dn_out: int,
    x: torch.Tensor,
    prog: int,
) -> tuple[torch.Tensor, torch.cuda.Event] | None:
    side = _State.side_stream
    if side is None or _State.moe_e_npu > 0:
        return None
    n = int(x.shape[0])
    n_chunks = (n + prog - 1) // prog
    if n_chunks <= 0 or n_chunks > 2 or n_chunks > len(_State.shared_down_banks_unsplit):
        return None
    rt = _State.rt
    cur = torch.cuda.current_stream()
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    x.record_stream(side)
    shared_down = torch.empty((n, dn_out), dtype=x.dtype, device=x.device)
    shared_down.record_stream(side)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        gu_chunks: list[tuple[int, int, int, int]] = []
        waited_gu: set[int] = set()
        try:
            for c in range(n_chunks):
                lo = c * prog
                hi = min(n, (c + 1) * prog)
                x_k = (
                    npu.rotate_bf16(x[lo:hi], _State.hadamard, out=_State.shared_rot_buf)
                    if _State.hadamard
                    else x[lo:hi]
                )
                seq = rt.kick(_SHARED_ID + idx, npu.GDN_IN, x_k, c, prog)
                gu_chunks.append((lo, hi, seq, c))
            gate_up = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
            for lo, hi, seq, bank in gu_chunks:
                rt.result_into(seq, [(gate_up[lo:hi], 0, n_out)], bank, accumulate=False, wait=True)
                waited_gu.add(bank)
            for _lo, _hi, seq, bank in gu_chunks:
                rt.retire(seq, bank)
            gu_chunks.clear()
        except BaseException:
            for _lo, _hi, seq, bank in gu_chunks:
                u4._abort_bank(rt, seq, bank, waited=(bank in waited_gu))
            raise
        dn_chunks: list[tuple[int, int, int, int]] = []
        waited_dn: set[int] = set()
        try:
            for c in range(n_chunks):
                lo = c * prog
                hi = min(n, (c + 1) * prog)
                act_c = u4._shared_act_for_npu(
                    sh, gate_up[lo:hi], _State.hadamard, _State.shared_down_rot_buf
                )
                if act_c is None:
                    for _lo, _hi, seq, dn_bank in dn_chunks:
                        u4._abort_bank(rt, seq, dn_bank, waited=False)
                    shared_down.copy_(u4._run_shared_act_down(sh, gate_up))
                    ev_done.record(side)
                    return shared_down, ev_done
                dn_bank = _State.shared_down_banks_unsplit[c]
                seq = rt.kick(_SHARED_DOWN_ID + idx, npu.GDN_IN, act_c, dn_bank, prog)
                dn_chunks.append((lo, hi, seq, dn_bank))
            for lo, hi, seq, dn_bank in dn_chunks:
                rt.result_into(seq, [(shared_down[lo:hi], 0, dn_out)], dn_bank, accumulate=False, wait=True)
                waited_dn.add(dn_bank)
            for _lo, _hi, seq, dn_bank in dn_chunks:
                rt.retire(seq, dn_bank)
            dn_chunks.clear()
        except BaseException:
            for _lo, _hi, seq, dn_bank in dn_chunks:
                u4._abort_bank(rt, seq, dn_bank, waited=(dn_bank in waited_dn))
            raise
        ev_done.record(side)
    return shared_down, ev_done


def _run_mlp_pinned(
    layer,
    idx: int,
    sub_bank: int,
    b_in: torch.Tensor,
    npu_bank: int,
    prog: int,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> torch.Tensor:
    """Runs layer.mlp with shared_expert.gate_up_proj [+ down_proj] pinned to `npu_bank`."""
    sh_info = _State.shared_layers.get(idx)
    if sh_info is None or prog <= 0 or b_in.shape[0] == 0 or not u4._rows_ok(b_in, _State.k):
        if prog > 0 and _State.moe_e_npu > 0 and u4._rows_ok(b_in, _State.k):
            prev = _enter_moe_npu(idx)
            try:
                return layer.mlp(b_in)
            finally:
                npu_moe.set_active(prev)
        return layer.mlp(b_in)

    sh, n_out, _is_bf16 = sh_info
    dn_info = _State.shared_down_layers.get(idx)
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    orig_se = getattr(experts, "_shared_experts", None)

    if not getattr(mlp, "replicate_shared_expert", False) and orig_se is not None:
        if u4._can_detach_shared_epilogue(experts, sh):
            orig_shape = b_in.shape
            x = b_in.view(-1, orig_shape[-1])
            chained = (
                _launch_async_shared_chain_pinned(idx, sh, n_out, dn_info[0], x, npu_bank, prog)
                if dn_info is not None
                else None
            )
            if chained is not None:
                shared_down, ev_done = chained
                ev0 = u4._record_event() if stats_sites is not None else None
                orig_entry = experts._forward_entry
                experts._shared_experts = None
                experts._forward_entry = torch.ops.vllm.moe_forward
                try:
                    routed = experts(hidden_states=x, router_logits=x)
                finally:
                    experts._shared_experts = orig_se
                    experts._forward_entry = orig_entry
                    ev1 = u4._record_event() if stats_sites is not None else None
                    torch.cuda.current_stream().wait_event(ev_done)
                ev2 = u4._record_event() if stats_sites is not None else None
                u4._apply_shared_epilogue(routed, shared_down, sh, x)
                ev3 = u4._record_event() if stats_sites is not None else None
                if stats_sites is not None:
                    stats_sites.append(("shared_chain", idx, sub_bank, x.shape[0], x.shape[0], ev0, ev1, ev2, ev3))
                return routed.view(orig_shape)
            k_b = min(x.shape[0], prog)
            seq = _kick_tracked(live_banks, _SHARED_ID + idx, x[:k_b], npu_bank, prog)
            ev0 = u4._record_event() if stats_sites is not None else None
            orig_entry = experts._forward_entry
            experts._shared_experts = None
            experts._forward_entry = torch.ops.vllm.moe_forward
            prev_moe = _enter_moe_npu(idx)
            try:
                routed = experts(hidden_states=x, router_logits=x)
            except BaseException:
                live_banks.pop(npu_bank, None)
                u4._abort_bank(_State.rt, seq, npu_bank, waited=False)
                raise
            finally:
                npu_moe.set_active(prev_moe)
                experts._shared_experts = orig_se
                experts._forward_entry = orig_entry
            shared_down = _finish_shared_one_bank(
                idx, sub_bank, sh, n_out, x, seq, npu_bank, k_b, ev0, stats_sites, live_banks,
                apply_gate=False,
            )
            u4._apply_shared_epilogue(routed, shared_down, sh, x)
            return routed.view(orig_shape)

        proxy = _NpuSharedExpertsPinned(
            orig_se, idx, sub_bank, sh, n_out, npu_bank, prog, stats_sites, live_banks,
        )
        experts._shared_experts = proxy
        prev_moe = _enter_moe_npu(idx)
        try:
            return mlp(b_in)
        finally:
            npu_moe.set_active(prev_moe)
            experts._shared_experts = orig_se
            proxy.abort()

    if getattr(mlp, "replicate_shared_expert", False) and experts is not None:
        orig_shape = b_in.shape
        x = b_in.view(-1, orig_shape[-1])
        if x.shape[0] == 0:
            return mlp(b_in)
        chained = (
            _launch_async_shared_chain_pinned(idx, sh, n_out, dn_info[0], x, npu_bank, prog)
            if dn_info is not None
            else None
        )
        if chained is not None:
            shared_down, ev_done = chained
            ev0 = u4._record_event() if stats_sites is not None else None
            try:
                routed = experts(hidden_states=x, router_logits=x)
            finally:
                ev1 = u4._record_event() if stats_sites is not None else None
                torch.cuda.current_stream().wait_event(ev_done)
            ev2 = u4._record_event() if stats_sites is not None else None
            u4._apply_shared_epilogue(routed, shared_down, sh, x)
            ev3 = u4._record_event() if stats_sites is not None else None
            if stats_sites is not None:
                stats_sites.append(("shared_chain", idx, sub_bank, x.shape[0], x.shape[0], ev0, ev1, ev2, ev3))
            return routed.view(orig_shape)
        k_b = min(x.shape[0], prog)
        seq = _kick_tracked(live_banks, _SHARED_ID + idx, x[:k_b], npu_bank, prog)
        ev0 = u4._record_event() if stats_sites is not None else None
        prev_moe = _enter_moe_npu(idx)
        try:
            routed = experts(hidden_states=x, router_logits=x)
        except BaseException:
            live_banks.pop(npu_bank, None)
            u4._abort_bank(_State.rt, seq, npu_bank, waited=False)
            raise
        finally:
            npu_moe.set_active(prev_moe)
        shared_down = _finish_shared_one_bank(
            idx, sub_bank, sh, n_out, x, seq, npu_bank, k_b, ev0, stats_sites, live_banks,
            apply_gate=False,
        )
        u4._apply_shared_epilogue(routed, shared_down, sh, x)
        return routed.view(orig_shape)

    return mlp(b_in)


# ---- Hybrid unsplit fast-path (2048 <= n < 4096 or non-splittable steps) ----


def _row_split_in_proj_unsplit(
    idx: int,
    mods: tuple,
    x: torch.Tensor,
    n_npu: int,
    prog: int,
    stats_sites: list | None,
) -> tuple[torch.Tensor, ...]:
    rt = _State.rt
    n = x.shape[0]
    x_kick = (
        npu.rotate_bf16(x[:n_npu], _State.hadamard, out=_State.rot_buf)
        if _State.hadamard
        else x[:n_npu]
    )
    seq = rt.kick(_IN_ID + idx, npu.GDN_IN, x_kick, 0, prog)
    ev0 = u4._record_event() if stats_sites is not None else None
    waited = False
    try:
        outs = [torch.empty((n, _linear_n_out(m)), dtype=x.dtype, device=x.device) for m in mods]
        if n_npu < n:
            x_tail = x[n_npu:]
            for out, m in zip(outs, mods):
                _run_linear_tail(m, x_tail, out[n_npu:])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, 0)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        if len(mods) >= 2 and _State.group_in.fused():
            _State.group_in.assemble_qwen4_into(idx, npu.GDN_IN, seq, 0, n_npu, outs)
            waited = True
        else:
            dests = []
            col = 0
            for out in outs:
                width = out.shape[1]
                dests.append((out[:n_npu], col, width))
                col += width
            rt.result_into(seq, dests, 0, accumulate=False, wait=(stats_sites is None))
            waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        u4._abort_bank(rt, seq, 0, waited=waited)
        raise
    rt.retire(seq, 0)
    if stats_sites is not None:
        stats_sites.append(("in_proj", idx, -1, n, n_npu, ev0, ev1, ev2, ev3))
    return tuple(outs)


class _OutProjStandInUnsplit(torch.nn.Module):
    def __init__(
        self,
        idx: int,
        orig,
        n_chunks: int,
        is_bf16: bool,
        n_npu: int,
        prog: int,
        stats_sites: list | None,
    ):
        super().__init__()
        object.__setattr__(self, "_orig", orig)
        self._idx = idx
        self._n_chunks = n_chunks
        spec = _linear_spec(orig)
        self._k_in = spec[1] if spec is not None else n_chunks * _State.k
        self._is_bf16 = is_bf16
        self._n_npu = n_npu
        self._prog = prog
        self._stats_sites = stats_sites

    def forward(self, x: torch.Tensor):
        rt = _State.rt
        if (
            not isinstance(x, torch.Tensor)
            or x.dim() != 2
            or x.shape[1] != self._k_in
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.shape[0] < _OUT_PROJ_MIN_TOKENS
            or self._n_npu <= 0
            or self._n_npu > x.shape[0]
        ):
            return self._orig(x)
        if x.stride(1) != 1:
            x = x.contiguous()
        n = x.shape[0]
        s = self._n_npu
        prog = self._prog
        n_out = _linear_n_out(self._orig)
        n_chunks = self._n_chunks

        if n_chunks == 1:
            bank0 = _State.out_banks[0]
            x_kick = (
                npu.rotate_bf16(x[:s], _State.hadamard, out=_State.rot_buf)
                if _State.hadamard
                else x[:s]
            )
            seq = rt.kick(_OUT0_ID + self._idx, npu.GDN_IN, x_kick, bank0, prog)
            ev0 = u4._record_event() if self._stats_sites is not None else None
            waited = False
            try:
                out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
                if s < n:
                    _run_linear_tail(self._orig, x[s:], out[s:])
                ev1 = u4._record_event() if self._stats_sites is not None else None
                if self._stats_sites is not None:
                    rt.wait(seq, bank0)
                    waited = True
                    ev2 = u4._record_event()
                else:
                    ev2 = None
                rt.result_into(
                    seq, [(out[:s], 0, n_out)], bank0, accumulate=False, wait=(self._stats_sites is None)
                )
                waited = True
                ev3 = u4._record_event() if self._stats_sites is not None else None
            except BaseException:
                u4._abort_bank(rt, seq, bank0, waited=waited)
                raise
            rt.retire(seq, bank0)
            if self._stats_sites is not None:
                self._stats_sites.append(("out_proj", self._idx, -1, n, s, ev0, ev1, ev2, ev3))
            return out, None

        seqs_and_banks: list[tuple[int, int]] = []
        try:
            for c in range(n_chunks):
                bank = _State.out_banks[c]
                xc = u4._chunk_x(x, s, c, rt.k, _State.out_pad_buf, _State.out_pad_rem)
                if _State.hadamard:
                    xc = npu.rotate_bf16(xc, _State.hadamard, out=_State.rot_buf)
                seq = rt.kick(_OUT_IDS[c] + self._idx, npu.GDN_IN, xc, bank, prog)
                seqs_and_banks.append((seq, bank))
        except BaseException:
            for seq, bank in seqs_and_banks:
                u4._abort_bank(rt, seq, bank, waited=False)
            raise

        if (
            self._stats_sites is None
            and _State.group_out2 is not None
            and _State.group_out2.size() == n_chunks
            and _State.group_out2.fused()
        ):
            seqs = [seq for seq, _ in seqs_and_banks]
            try:
                if self._is_bf16:
                    out = _State.group_out2.assemble_q35([self._orig.weight], x, s, seqs, 0)[0]
                else:
                    out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
                    if s < n:
                        _run_linear_tail(self._orig, x[s:], out[s:])
                    out = _State.group_out2.assemble_q35_into(s, seqs, 0, [out])[0]
            except BaseException:
                for seq, bank in seqs_and_banks:
                    u4._abort_bank(rt, seq, bank, waited=False)
                raise
            return out, None

        ev0 = u4._record_event() if self._stats_sites is not None else None
        waited_banks: set[int] = set()
        try:
            out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
            if s < n:
                _run_linear_tail(self._orig, x[s:], out[s:])
            ev1 = u4._record_event() if self._stats_sites is not None else None
            for seq, bank in seqs_and_banks:
                rt.wait(seq, bank)
                waited_banks.add(bank)
            ev2 = u4._record_event() if self._stats_sites is not None else None
            for i, (seq, bank) in enumerate(seqs_and_banks):
                rt.result_into(seq, [(out[:s], 0, n_out)], bank, accumulate=(i > 0), wait=False)
            ev3 = u4._record_event() if self._stats_sites is not None else None
        except BaseException:
            for seq, bank in seqs_and_banks:
                u4._abort_bank(rt, seq, bank, waited=(bank in waited_banks))
            raise
        for seq, bank in seqs_and_banks:
            rt.retire(seq, bank)
        if self._stats_sites is not None:
            self._stats_sites.append(("out_proj", self._idx, -1, n, s, ev0, ev1, ev2, ev3))
        return out, None


def _kick_shared_unsplit(idx: int, x: torch.Tensor, prog: int) -> list[tuple[int, int, int, int]]:
    rt = _State.rt
    n = x.shape[0]
    want = min(rt.banks, 2, (n + prog - 1) // prog)
    chunks: list[tuple[int, int, int, int]] = []
    try:
        for bank in range(want):
            lo = bank * prog
            hi = min(n, (bank + 1) * prog)
            x_kick = (
                npu.rotate_bf16(x[lo:hi], _State.hadamard, out=_State.rot_buf)
                if _State.hadamard
                else x[lo:hi]
            )
            seq = rt.kick(_SHARED_ID + idx, npu.GDN_IN, x_kick, bank, prog)
            chunks.append((lo, hi, seq, bank))
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            u4._abort_bank(rt, seq, bank, waited=False)
        raise
    return chunks


def _finish_shared_unsplit(
    idx: int,
    sh,
    n_out: int,
    x: torch.Tensor,
    chunks: list[tuple[int, int, int, int]],
    ev0,
    stats_sites: list | None,
    apply_gate: bool = True,
) -> torch.Tensor:
    rt = _State.rt
    n = x.shape[0]
    done = chunks[-1][1]
    waited_banks: set[int] = set()
    try:
        gate_up = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
        if done < n:
            _run_linear_tail(sh.gate_up_proj, x[done:], gate_up[done:])
        ev1 = u4._record_event() if stats_sites is not None else None
        for _lo, _hi, seq, bank in chunks:
            rt.wait(seq, bank)
            waited_banks.add(bank)
        ev2 = u4._record_event() if stats_sites is not None else None
        for lo, hi, seq, bank in chunks:
            rt.result_into(seq, [(gate_up[lo:hi], 0, n_out)], bank, accumulate=False, wait=False)
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            u4._abort_bank(rt, seq, bank, waited=(bank in waited_banks))
        chunks.clear()
        raise
    try:
        for _lo, _hi, seq, bank in chunks:
            rt.retire(seq, bank)
    finally:
        chunks.clear()
    if stats_sites is not None:
        stats_sites.append(("shared", idx, -1, n, done, ev0, ev1, ev2, ev3))

    out = u4._shared_act(sh, gate_up)
    out, _ = sh.down_proj(out)
    if apply_gate and getattr(sh, "expert_gate", None) is not None:
        out = F.sigmoid(sh.expert_gate(x)[0]) * out
    return out


class _NpuSharedExpertsUnsplit(torch.nn.Module):
    def __init__(self, orig, idx: int, sh, n_out: int, prog: int, stats_sites: list | None):
        super().__init__()
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_sh", sh)
        self._idx = idx
        self._n_out = n_out
        self._prog = prog
        self._stats_sites = stats_sites
        self._chunks: list[tuple[int, int, int, int]] = []
        self._x: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        self._ev0 = None
        self._active = False

    def maybe_forward_async(self, shared_experts_input: torch.Tensor | None) -> bool:
        rt = _State.rt
        if (
            shared_experts_input is None
            or shared_experts_input.shape[0] == 0
            or not u4._rows_ok(shared_experts_input, rt.k)
        ):
            self._active = False
            return self._orig.maybe_forward_async(shared_experts_input)
        self._chunks = _kick_shared_unsplit(self._idx, shared_experts_input, self._prog)
        self._x = shared_experts_input
        self._ev0 = u4._record_event() if self._stats_sites is not None else None
        self._active = True
        return True

    def forward(self, shared_experts_input: torch.Tensor, order) -> None:
        if self._active:
            return None
        return self._orig(shared_experts_input, order)

    def wait(self) -> None:
        if not self._active:
            self._orig.wait()
            return
        x, self._x = self._x, None
        assert x is not None
        self._out = _finish_shared_unsplit(
            self._idx, self._sh, self._n_out, x, self._chunks, self._ev0, self._stats_sites
        )

    @property
    def output(self) -> torch.Tensor:
        if self._active:
            out, self._out = self._out, None
            self._active = False
            assert out is not None
            return out
        return self._orig.output

    def abort(self) -> None:
        rt = _State.rt
        for _lo, _hi, seq, bank in self._chunks:
            if rt is not None:
                u4._abort_bank(rt, seq, bank, waited=False)
        self._chunks.clear()
        self._x = None
        self._out = None
        self._active = False


def _run_mlp_unsplit(
    layer,
    idx: int,
    b_in: torch.Tensor,
    prog: int,
    stats_sites: list | None,
) -> torch.Tensor:
    sh_info = _State.shared_layers.get(idx)
    if sh_info is None or prog <= 0 or b_in.shape[0] == 0 or not u4._rows_ok(b_in, _State.k):
        if prog > 0 and _State.moe_e_npu > 0 and u4._rows_ok(b_in, _State.k):
            prev = _enter_moe_npu(idx)
            try:
                return layer.mlp(b_in)
            finally:
                npu_moe.set_active(prev)
        return layer.mlp(b_in)

    sh, n_out, _is_bf16 = sh_info
    dn_info = _State.shared_down_layers.get(idx)
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    orig_se = getattr(experts, "_shared_experts", None)

    if not getattr(mlp, "replicate_shared_expert", False) and orig_se is not None:
        if u4._can_detach_shared_epilogue(experts, sh):
            orig_shape = b_in.shape
            x = b_in.view(-1, orig_shape[-1])
            chained = (
                _launch_async_shared_chain_unsplit(idx, sh, n_out, dn_info[0], x, prog)
                if dn_info is not None
                else None
            )
            if chained is not None:
                shared_down, ev_done = chained
                ev0 = u4._record_event() if stats_sites is not None else None
                orig_entry = experts._forward_entry
                experts._shared_experts = None
                experts._forward_entry = torch.ops.vllm.moe_forward
                try:
                    routed = experts(hidden_states=x, router_logits=x)
                finally:
                    experts._shared_experts = orig_se
                    experts._forward_entry = orig_entry
                    ev1 = u4._record_event() if stats_sites is not None else None
                    torch.cuda.current_stream().wait_event(ev_done)
                ev2 = u4._record_event() if stats_sites is not None else None
                u4._apply_shared_epilogue(routed, shared_down, sh, x)
                ev3 = u4._record_event() if stats_sites is not None else None
                if stats_sites is not None:
                    stats_sites.append(("shared_chain", idx, -1, x.shape[0], x.shape[0], ev0, ev1, ev2, ev3))
                return routed.view(orig_shape)
            chunks = _kick_shared_unsplit(idx, x, prog)
            ev0 = u4._record_event() if stats_sites is not None else None
            orig_entry = experts._forward_entry
            experts._shared_experts = None
            experts._forward_entry = torch.ops.vllm.moe_forward
            prev_moe = _enter_moe_npu(idx)
            try:
                routed = experts(hidden_states=x, router_logits=x)
            except BaseException:
                for _lo, _hi, seq, bank in chunks:
                    u4._abort_bank(_State.rt, seq, bank, waited=False)
                raise
            finally:
                npu_moe.set_active(prev_moe)
                experts._shared_experts = orig_se
                experts._forward_entry = orig_entry
            shared_down = _finish_shared_unsplit(
                idx, sh, n_out, x, chunks, ev0, stats_sites, apply_gate=False
            )
            u4._apply_shared_epilogue(routed, shared_down, sh, x)
            return routed.view(orig_shape)

        proxy = _NpuSharedExpertsUnsplit(orig_se, idx, sh, n_out, prog, stats_sites)
        experts._shared_experts = proxy
        prev_moe = _enter_moe_npu(idx)
        try:
            return mlp(b_in)
        finally:
            npu_moe.set_active(prev_moe)
            experts._shared_experts = orig_se
            proxy.abort()

    if getattr(mlp, "replicate_shared_expert", False) and experts is not None:
        orig_shape = b_in.shape
        x = b_in.view(-1, orig_shape[-1])
        if x.shape[0] == 0:
            return mlp(b_in)
        chained = (
            _launch_async_shared_chain_unsplit(idx, sh, n_out, dn_info[0], x, prog)
            if dn_info is not None
            else None
        )
        if chained is not None:
            shared_down, ev_done = chained
            ev0 = u4._record_event() if stats_sites is not None else None
            try:
                routed = experts(hidden_states=x, router_logits=x)
            finally:
                ev1 = u4._record_event() if stats_sites is not None else None
                torch.cuda.current_stream().wait_event(ev_done)
            ev2 = u4._record_event() if stats_sites is not None else None
            u4._apply_shared_epilogue(routed, shared_down, sh, x)
            ev3 = u4._record_event() if stats_sites is not None else None
            if stats_sites is not None:
                stats_sites.append(("shared_chain", idx, -1, x.shape[0], x.shape[0], ev0, ev1, ev2, ev3))
            return routed.view(orig_shape)
        chunks = _kick_shared_unsplit(idx, x, prog)
        ev0 = u4._record_event() if stats_sites is not None else None
        prev_moe = _enter_moe_npu(idx)
        try:
            routed = experts(hidden_states=x, router_logits=x)
        except BaseException:
            for _lo, _hi, seq, bank in chunks:
                u4._abort_bank(_State.rt, seq, bank, waited=False)
            raise
        finally:
            npu_moe.set_active(prev_moe)
        shared_down = _finish_shared_unsplit(
            idx, sh, n_out, x, chunks, ev0, stats_sites, apply_gate=False
        )
        u4._apply_shared_epilogue(routed, shared_down, sh, x)
        return routed.view(orig_shape)

    return mlp(b_in)


def _on_chain_error(e: RuntimeError) -> None:
    npu.close_quietly(_State.rt)
    _State.failed = True
    _State.rt = _State.group_in = _State.group_out2 = _State.out_pad_buf = _State.rot_buf = None
    _State.shared_rot_buf = _State.shared_down_rot_buf = _State.side_stream = None
    _State.shared_down_bank = -1
    _State.out_pad_rem = 0
    _logger().error("libstrix: npu prefill off (Qwen3.5 banks3) after a failed NPU chain: %s", e)


def forward_unsplit(model, input_ids, positions, inputs_embeds=None):
    """Hybrid all-layers unsplit fast-path on banks3's 3-bank runtime
    (used for 2048 <= n < STRIX_NPU_BANKS3_MIN_TOKENS and non-splittable steps)."""
    rt = _State.rt
    n = int(positions.shape[-1])
    n_npu, prog = (0, 0) if _GPU_ONLY else u4.pick_step_rows(n, _State.sizes, _ROW_SPLIT)

    t0 = time.perf_counter()
    stats_sites: list | None = [] if _STATS else None
    if stats_sites is not None:
        rt.take_stats()

    hidden = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
    residual = None
    aux_layers = set(getattr(model, "aux_hidden_state_layers", ()))
    aux_out: list[torch.Tensor] = [hidden.clone()] if 0 in aux_layers else []

    for idx, layer in enumerate(model.layers):
        normed, residual = _apply_norm(layer.input_layernorm, hidden, residual)

        given = None
        in_mods = _State.in_layers.get(idx)
        if in_mods is not None and n_npu > 0 and u4._rows_ok(normed, _State.k):
            given = _row_split_in_proj_unsplit(idx, in_mods, normed, n_npu, prog, stats_sites)

        out_info = _State.out_layers.get(idx)
        use_out = out_info is not None and n_npu > 0 and normed.shape[0] >= _OUT_PROJ_MIN_TOKENS

        if layer.layer_type == "linear_attention":
            m = layer.linear_attn
            saved_in = (m.in_proj_qkvz, m.in_proj_ba) if given is not None else None
            saved_out = m.out_proj if use_out else None
            if given is not None:
                m.in_proj_qkvz, m.in_proj_ba = q4._Given(), q4._Given()
                m.in_proj_qkvz.out, m.in_proj_ba.out = given
            if use_out:
                orig_mod, nh, is_bf16 = out_info
                m.out_proj = _OutProjStandInUnsplit(idx, orig_mod, nh, is_bf16, n_npu, prog, stats_sites)
            try:
                hidden = m(hidden_states=normed)
            finally:
                if saved_in is not None:
                    m.in_proj_qkvz, m.in_proj_ba = saved_in
                if saved_out is not None:
                    m.out_proj = saved_out
        else:
            a = layer.self_attn
            saved_in = a.qkv_proj if given is not None else None
            saved_out = a.o_proj if use_out else None
            if given is not None:
                a.qkv_proj = q4._Given()
                a.qkv_proj.out = given[0]
            if use_out:
                orig_mod, nh, is_bf16 = out_info
                a.o_proj = _OutProjStandInUnsplit(idx, orig_mod, nh, is_bf16, n_npu, prog, stats_sites)
            try:
                hidden = a(hidden_states=normed, positions=positions)
            finally:
                if saved_in is not None:
                    a.qkv_proj = saved_in
                if saved_out is not None:
                    a.o_proj = saved_out

        hidden = q35._scale(layer, hidden, "attn")
        mlp_in, residual = _apply_norm(layer.post_attention_layernorm, hidden, residual)
        hidden = _run_mlp_unsplit(layer, idx, mlp_in, prog, stats_sites)
        hidden = q35._scale(layer, hidden, "ffn")
        if idx + 1 in aux_layers:
            aux_out.append(hidden + residual)

    out, _ = _apply_norm(model.norm, hidden, residual)

    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _on_chain_error(e)
        raise

    if stats_sites is not None:
        _write_stats(
            rt, "banks3_unsplit", n, n_npu, 0, prog, False,
            (time.perf_counter() - t0) * 1e3, 0.0, None, stats_sites,
        )

    if aux_out:
        return out, aux_out
    return out


def forward(model, input_ids, positions, inputs_embeds=None, profile: bool = False):
    """Qwen3_5Model.forward using the 3-site 2-bank 3-NPU-bank super-pipeline."""
    from vllm.forward_context import override_forward_context

    rt = _State.rt
    n = int(positions.shape[-1])
    a, prog = pick_split(n, _State.sizes)
    if _GPU_ONLY:
        prog = 0
    rows = (slice(0, a), slice(a, n))
    layers = model.layers

    t0 = time.perf_counter()
    stats_sites: list | None = [] if _STATS else None
    wake_stats: dict | None = None
    host_ctx_ms = 0.0

    live_banks: dict[int, int] = {}
    built_bank_ctx = False

    try:
        # Lightweight wake kick (1-panel shared layer at `prog`) while embedding
        # and bank-context preparation run, selecting `prog` with zero switches.
        wake_seq: int | None = None
        if prog > 0 and _State.wake_lid is not None and _State.wake_x is not None:
            wake_seq = _kick_tracked(live_banks, _State.wake_lid, _State.wake_x, 0, prog, rotate=False)
        elif stats_sites is not None:
            rt.take_stats()

        hidden = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        aux_layers = set(getattr(model, "aux_hidden_state_layers", ()))
        aux: dict[int, list[torch.Tensor]] = {0: [hidden.clone()]} if 0 in aux_layers else {}

        t_ctx0 = time.perf_counter()
        if profile:
            ctx = [None, None]
        else:
            built_bank_ctx = True
            ctx = q4._bank_contexts(a, n)
        if stats_sites is not None:
            host_ctx_ms = (time.perf_counter() - t_ctx0) * 1e3

        if wake_seq is not None:
            rt.wait(wake_seq, 0)
            _retire_tracked(live_banks, wake_seq, 0)
            if stats_sites is not None:
                st = rt.take_stats()
                i = 3 * npu.GDN_IN
                wake_stats = {
                    "chains": st[i],
                    "busy_ms": round(st[i + 1] / 1e6, 2),
                    "k2d_ms": round(st[i + 2] / 1e6, 2),
                }

        pos = [positions[..., r] for r in rows]
        state: list[tuple[torch.Tensor, torch.Tensor | None]] = [(hidden[r], None) for r in rows]
        # Per bank: (normed_input, residual, in_proj_seq or None, npu_rows, ev0)
        pre: list[tuple | None] = [None, None]

        def premix(sub_bank: int, idx: int, layer, npu_bank: int) -> None:
            h_b, res_b = state[sub_bank]
            normed, res_b = _apply_norm(layer.input_layernorm, h_b, res_b)
            seq = None
            k_b = 0
            ev0 = None
            if prog > 0 and idx in _State.in_layers and u4._rows_ok(normed, _State.k):
                k_b = min(normed.shape[0], prog)
                seq = _kick_tracked(live_banks, _IN_ID + idx, normed[:k_b], npu_bank, prog)
                ev0 = u4._record_event() if stats_sites is not None else None
            pre[sub_bank] = (normed, res_b, seq, k_b, ev0)

        if len(layers) > 0:
            premix(0, 0, layers[0], 0)
            premix(1, 0, layers[0], 1)

        # ---- Main 4-step super-pipeline loop (all layers 0..L-1) ----
        for idx, layer in enumerate(layers):
            nxt = layers[idx + 1] if idx + 1 < len(layers) else None
            want_aux = (idx + 1) in aux_layers
            aux_pair: list[torch.Tensor] = []

            in_mods = _State.in_layers.get(idx)
            out_info = _State.out_layers.get(idx)
            capture_out = out_info is not None and prog > 0

            # -- Step 1: Bank 0 mixer core + kick out_proj(idx, 0) on Banks [0, 2] --
            normed0, res0, seq0, k0, ev0_0 = pre[0]
            pre[0] = None
            given0 = None
            if seq0 is not None:
                assert in_mods is not None
                given0 = _assemble_in_proj(idx, 0, in_mods, normed0, seq0, 0, k0, ev0_0, stats_sites, live_banks)
            with nullcontext() if ctx[0] is None else override_forward_context(ctx[0]):
                res_m0, cap0 = _run_mixer_core(layer, normed0, pos[0], given0, capture_out)
            if cap0:
                assert out_info is not None
                attn_out0, out_pend0 = _kick_out_proj(idx, out_info, res_m0, prog, live_banks, stats_sites)
            else:
                attn_out0, out_pend0 = res_m0, None

            # -- Step 2: Bank 1 mixer core (hides out_proj_0) + assemble out_proj_0 + kick out_proj_1 --
            normed1, res1, seq1, k1, ev0_1 = pre[1]
            pre[1] = None
            given1 = None
            if seq1 is not None:
                assert in_mods is not None
                given1 = _assemble_in_proj(idx, 1, in_mods, normed1, seq1, 1, k1, ev0_1, stats_sites, live_banks)
            with nullcontext() if ctx[1] is None else override_forward_context(ctx[1]):
                res_m1, cap1 = _run_mixer_core(layer, normed1, pos[1], given1, capture_out)
            if out_pend0 is not None:
                attn_out0 = _assemble_out_proj(idx, 0, out_pend0, stats_sites, live_banks)
            if cap1:
                assert out_info is not None
                attn_out1, out_pend1 = _kick_out_proj(idx, out_info, res_m1, prog, live_banks, stats_sites)
            else:
                attn_out1, out_pend1 = res_m1, None

            # -- Step 3: Bank 0 norm + shared_0 [Bank 1] + MoE_0 (hides out_proj_1 & shared_0 100%)
            #            + assemble out_proj_1 [Banks 0 & 2] + premix(idx+1, 0) [Bank 0] --
            with nullcontext() if ctx[0] is None else override_forward_context(ctx[0]):
                attn_out0 = q35._scale(layer, attn_out0, "attn")
                mlp_in0, res0 = _apply_norm(layer.post_attention_layernorm, attn_out0, res0)
                h0 = _run_mlp_pinned(layer, idx, 0, mlp_in0, 1, prog, stats_sites, live_banks)
                h0 = q35._scale(layer, h0, "ffn")
                state[0] = (h0, res0)
            if out_pend1 is not None:
                attn_out1 = _assemble_out_proj(idx, 1, out_pend1, stats_sites, live_banks)
            if want_aux:
                aux_pair.append(state[0][0] + state[0][1])
            if nxt is not None:
                premix(0, idx + 1, nxt, 0)

            # -- Step 4: Bank 1 norm + shared_1 [Bank 2] + MoE_1 (hides in_proj(idx+1, 0) + shared_1)
            #            + premix(idx+1, 1) [Bank 1] --
            with nullcontext() if ctx[1] is None else override_forward_context(ctx[1]):
                attn_out1 = q35._scale(layer, attn_out1, "attn")
                mlp_in1, res1 = _apply_norm(layer.post_attention_layernorm, attn_out1, res1)
                h1 = _run_mlp_pinned(layer, idx, 1, mlp_in1, 2, prog, stats_sites, live_banks)
                h1 = q35._scale(layer, h1, "ffn")
                state[1] = (h1, res1)
            if want_aux:
                aux_pair.append(state[1][0] + state[1][1])
                aux[idx + 1] = aux_pair
            if nxt is not None:
                premix(1, idx + 1, nxt, 1)

        sample = []
        for b in (0, 1):
            h_b, r_b = state[b]
            out_b, _ = _apply_norm(model.norm, h_b, r_b)
            sample.append(out_b)
        if not profile:
            q4._restore_step_metadata()
    except BaseException:
        _abort_live_banks(live_banks)
        if built_bank_ctx:
            try:
                q4._restore_step_metadata()
            except Exception:  # noqa: BLE001
                pass
        raise

    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _on_chain_error(e)
        raise

    if stats_sites is not None:
        _write_stats(
            rt, "banks3", n, a, n - a, prog, profile,
            (time.perf_counter() - t0) * 1e3, host_ctx_ms, wake_stats, stats_sites,
        )

    out = torch.cat(sample)
    if aux_layers:
        return out, [torch.cat(aux[i]) for i in sorted(aux)]
    return out


def _write_stats(
    rt,
    mode: str,
    n: int,
    a: int,
    b: int,
    prog: int,
    profile: bool,
    wall_ms: float,
    host_ctx_ms: float,
    wake_stats: dict | None,
    stats_sites: list,
) -> None:
    st = rt.take_stats()
    i = 3 * npu.GDN_IN
    sites = []
    for kind, layer, sub_bank, rows, npu_rows, ev0, ev1, ev2, ev3 in stats_sites:
        sites.append({
            "kind": kind,
            "layer": layer,
            "bank_half": sub_bank,
            "n": rows,
            "npu_rows": npu_rows,
            "window_ms": round(ev0.elapsed_time(ev1), 3),
            "stall_ms": round(ev1.elapsed_time(ev2), 3),
            "epilogue_ms": round(ev2.elapsed_time(ev3), 3),
        })
    rec = {
        "model": "qwen3_5",
        "mode": mode,
        "n": n,
        "a": a,
        "b": b,
        "prog": prog,
        "profile": bool(profile),
        "wall_ms": round(wall_ms, 2),
        "host_ctx_ms": round(host_ctx_ms, 2),
        "wake": wake_stats,
        "gdn_in": {"chains": st[i], "busy_ms": round(st[i + 1] / 1e6, 2), "k2d_ms": round(st[i + 2] / 1e6, 2)},
        "counters": rt.counters(),
        "sites": sites,
    }
    with open(_STATS, "a") as f:
        f.write(json.dumps(rec) + "\n")


def maybe_forward(
    wrapper,
    inner,
    orig,
    input_ids,
    positions,
    intermediate_tensors=None,
    inputs_embeds=None,
    **kwargs,
):
    """Dispatch entry from qwen3_5.npu's patched forward when mode == 'banks3'."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    n = int(positions.shape[-1])
    st = q4._State.step
    can_npu = (
        n >= _MIN_TOKENS
        and (input_ids is not None or inputs_embeds is not None)
        and (intermediate_tensors is None or inputs_embeds is not None)
        and not _State.failed
        and not torch.cuda.is_current_stream_capturing()
        and not getattr(inner, "use_sequence_parallel", False)
        and not getattr(inner, "mlp_output_is_partial", False)
        and getattr(inner, "start_layer", 0) == 0
        and getattr(inner, "end_layer", len(inner.layers)) == len(inner.layers)
    )
    if not can_npu or _runtime(inner) is None:
        return orig(wrapper, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    profile = is_forward_context_available() and get_forward_context().attn_metadata is None
    can_banks3_len = n >= _BANKS3_MIN_TOKENS and n >= 2 * npu.ROW_GRANULARITY

    if profile:
        # Always execute `orig` during vLLM's startup profile_run after
        # `_runtime(inner)` has opened the NPU and reserved its pinned memory
        # via `npu.reserve_for_kv_sizing`. Splitting `n` into two half-banks
        # during profile_run causes vLLM's `WorkspaceManager` to lock FusedMoE
        # workspaces at half batch size and fail later on any unsplit full-n
        # step (multi-request / draft / checkpoint-incompatible), and skips
        # Inductor compilation on VLLM_COMPILE models (e.g. MiniCPM-V-4.7).
        return orig(wrapper, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    use_banks3 = (
        can_banks3_len
        and st is not None
        and "prepare" in st
        and st["input_batch"].num_tokens == n
        and st["input_batch"].num_draft_tokens_per_req is None
        and int(st["input_batch"].query_start_loc_np[-1]) == n
        and _checkpoints_bank_compatible(st["input_batch"], pick_split(n, _State.sizes)[0])
    )
    if not use_banks3 and not _GPU_ONLY and u4.pick_step_rows(n, _State.sizes, _ROW_SPLIT)[0] == 0:
        return orig(wrapper, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    if use_banks3:
        return forward(inner, input_ids, positions, inputs_embeds, profile=False)
    return forward_unsplit(inner, input_ids, positions, inputs_embeds)
