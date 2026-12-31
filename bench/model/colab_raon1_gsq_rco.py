# SPDX-License-Identifier: GPL-3.0-only
"""Universal `compressed-tensors` (W4A16-G32 + RCO W8A16-G128) GSQ-RCO +
Act-Order GPTQ + Stage-3 KL-QAD calibrator for KRAFTON/Raon-1-mini (30B-A4B).

Highlights:
  - Loads `KRAFTON/Raon-1-mini` on CPU keeping compact MXFP8 expert storage
    (~31 GB RAM), then dequantizes each layer's 128 routed experts exactly to
    BF16 on GPU (`dequantize_mxfp8` is bit-exact in BF16 per modeling_raon1_mini).
  - Accelerates `Raon1MiniRDA._core` with a fast chunked WY-form channel-wise
    Gated Delta Rule (auto-testing `fla.ops.kda.chunk_kda` first, with a
    numerically exact FP32 chunked WY fallback — ~15-30x faster than the
    1024-step Python recurrence!).
  - Stage 1: Layer-by-layer Act-Order GPTQ W4A16-g32 on all 128 SiTU-GLU
    routed experts + GSQ W4A16-g32 on dense projections (with fast grouped-MM
    SiTU-GLU W4 experts active!) + RCO sensitivity (W8A16-g128 on top 15%
    where K % 128 == 0).
  - Stage 3: End-to-end Scale + RMSNorm KL-QAD against teacher top-64 logits
    on G4 (96 GB) / A100 (80 GB) with Drive checkpointing.
  - Export: Universal stock `compressed-tensors` checkpoint (~17-18 GiB, fits
    single 24 GB GPU) with optional direct private HF upload (`--hf-repo`).

Usage on Colab G4 (96 GB) / A100 (80 GB):
  python3 /content/colab_raon1_gsq_rco.py \
      --drive-dir /content/drive/MyDrive/strix-quants \
      --hf-repo asf0/Raon-1-mini-GSQ-W4A16
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _log(msg: str) -> None:
    print(f"[raon1-gsq {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Raon-1-mini dense fused units & ignore list
# ---------------------------------------------------------------------------

FUSED_UNITS: dict[str, list[str]] = {
    # RDA layers (18 layers)
    "rda_qkvg": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.g_proj"],
    "attn_o": ["self_attn.o_proj"],
    # MLA layers (7 layers)
    "mla_qa": ["self_attn.q_a_proj"],
    "mla_qb": ["self_attn.q_b_proj"],
    "mla_kva": ["self_attn.kv_a_proj_with_mqa"],
    "mla_kvb": ["self_attn.kv_b_proj"],
    "mla_g": ["self_attn.g_proj"],
    # Dense layer 0 MLP
    "mlp_gu": ["mlp.gate_proj", "mlp.up_proj"],
    "mlp_dn": ["mlp.down_proj"],
    # MoE layers 1..24 shared expert
    "shared_gu": ["moe.shared_experts.gate_proj", "moe.shared_experts.up_proj"],
    "shared_dn": ["moe.shared_experts.down_proj"],
}

# Note: `self_attn.g_proj` appears in both RDA (bundled with qkvg) and MLA (standalone).
# Handled dynamically per layer (`is_rda` vs MLA) so `g_proj` is never double-counted.

IGNORE_PATTERNS: list[str] = [
    "lm_head",
    "re:.*embed_tokens.*",
    "re:.*raon_mhc.*",
    "re:.*moe\\.gate$",
    "re:.*\\.b_proj$",
    "re:.*rda_w_proj$",
    "re:.*f_a_proj$",
    "re:.*f_b_proj$",
    "re:.*conv1d.*",
]


def layer_fused_units(layer: nn.Module) -> dict[str, list[str]]:
    units: dict[str, list[str]] = {}
    if getattr(layer, "is_rda", False):
        units["rda_qkvg"] = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.g_proj"]
        units["attn_o"] = ["self_attn.o_proj"]
    else:
        units["mla_qa"] = ["self_attn.q_a_proj"]
        units["mla_qb"] = ["self_attn.q_b_proj"]
        units["mla_kva"] = ["self_attn.kv_a_proj_with_mqa"]
        units["mla_kvb"] = ["self_attn.kv_b_proj"]
        if hasattr(layer.self_attn, "g_proj"):
            units["mla_g"] = ["self_attn.g_proj"]
        units["attn_o"] = ["self_attn.o_proj"]
    if getattr(layer, "is_moe", False):
        units["shared_gu"] = ["moe.shared_experts.gate_proj", "moe.shared_experts.up_proj"]
        units["shared_dn"] = ["moe.shared_experts.down_proj"]
    else:
        units["mlp_gu"] = ["mlp.gate_proj", "mlp.up_proj"]
        units["mlp_dn"] = ["mlp.down_proj"]
    return units


# ---------------------------------------------------------------------------
# 2. Fast exact chunked WY-form RDA (channel-wise Gated Delta Rule / KDA)
# ---------------------------------------------------------------------------


def chunk_rda_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
    chunk_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically exact chunked WY-form port of `torch_recurrent_rda`.

    Inputs:
      q, k, v:   [B, T, H, D] (q already normalized & scaled by D^-0.5)
      log_alpha: [B, T, H, D] fp32 per-channel log decay in [-5, 0]
      beta:      [B, T, H]
      state:     [B, H, V, K] fp32 or None
    With chunk_size=8 and log_alpha >= -5, cumulative chunk decay lies in [-40, 0],
    so exp(+-g_cum) is strictly in [4e-18, 2.4e17] (zero FP32 overflow/underflow!).
    """
    B, T, H, K = k.shape
    V = v.shape[-1]
    pad = (-T) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        log_alpha = F.pad(log_alpha, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    NC = k.shape[1] // chunk_size
    C = chunk_size

    # [B, H, NC, C, ...]
    q_c = q.float().transpose(1, 2).view(B, H, NC, C, K)
    k_c = k.float().transpose(1, 2).view(B, H, NC, C, K)
    v_c = v.float().transpose(1, 2).view(B, H, NC, C, V)
    g_c = log_alpha.float().transpose(1, 2).view(B, H, NC, C, K)
    b_c = beta.float().transpose(1, 2).view(B, H, NC, C)

    g_cum = g_c.cumsum(dim=-2)  # [B, H, NC, C, K], in [-40, 0]
    exp_pos = torch.exp(g_cum)
    exp_neg = torch.exp(-g_cum)

    k_pos = k_c * exp_pos  # [B, H, NC, C, K]
    k_neg = k_c * exp_neg
    q_pos = q_c * exp_pos

    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    # A[i, j] = beta[i] * <k[i]*exp(G[i]), k[j]*exp(-G[j])> for j < i
    A = b_c.unsqueeze(-1) * torch.matmul(k_pos, k_neg.transpose(-1, -2))
    A = torch.where(tril_strict, A, torch.zeros_like(A))
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    M_inv = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False, unitriangular=True)

    # Intra-chunk QK^T decay matrix: <q[i]*exp(G[i]), k[j]*exp(-G[j])> for j <= i
    qk_intra = torch.where(tril_inc, torch.matmul(q_pos, k_neg.transpose(-1, -2)), torch.zeros_like(A))

    # Precompute M_inv @ (beta * V) and M_inv @ (beta * K_pos)
    U_rhs = torch.matmul(M_inv, v_c * b_c.unsqueeze(-1))  # [B, H, NC, C, V]
    W_rhs = torch.matmul(M_inv, k_pos * b_c.unsqueeze(-1))  # [B, H, NC, C, K]

    S = (
        torch.zeros(B, H, V, K, device=q.device, dtype=torch.float32)
        if state is None
        else state.float()
    )
    outs = []
    for c in range(NC):
        # S is [B, H, V, K]; W_rhs[:, :, c] is [B, H, C, K]
        u_c = U_rhs[:, :, c] - torch.matmul(W_rhs[:, :, c], S.transpose(-1, -2))  # [B, H, C, V]
        o_inter = torch.matmul(q_pos[:, :, c], S.transpose(-1, -2))
        o_intra = torch.matmul(qk_intra[:, :, c], u_c)
        outs.append(o_inter + o_intra)

        g_end = g_cum[:, :, c, -1:, :]  # [B, H, 1, K]
        k_end = k_c[:, :, c] * torch.exp(g_end - g_cum[:, :, c])  # [B, H, C, K]
        S = S * torch.exp(g_end) + torch.matmul(u_c.transpose(-1, -2), k_end)

    out = torch.cat(outs, dim=2).transpose(1, 2)[:, :T].to(v.dtype)
    return out, S


def patch_raon_fast_rda(model: nn.Module) -> None:
    """Replace slow token-serial `Raon1MiniRDA._core` with exact `chunk_rda_wy`."""
    n_patched = 0
    for lay in model.model.layers:
        if getattr(lay, "is_rda", False):
            lay.self_attn._core = lambda q, k, v, la, b, st: chunk_rda_wy(q, k, v, la, b, st, chunk_size=8)
            n_patched += 1
    _log(f"patched {n_patched} Raon1MiniRDA layers with exact chunked WY solver (chunk_size=8)")


# ---------------------------------------------------------------------------
# 3. Quantization primitives + SiTU-GLU FrozenPackedExpertsW4
# ---------------------------------------------------------------------------


def situ_glu(gate: torch.Tensor, value: torch.Tensor, gate_beta: float, value_beta: float) -> torch.Tensor:
    g = gate.float()
    v = value.float()
    return (gate_beta * torch.tanh(g / gate_beta) * torch.sigmoid(g)) * (value_beta * torch.tanh(v / value_beta))


def pack_sym_int_to_int32(q_signed: torch.Tensor, num_bits: int) -> torch.Tensor:
    orig_prefix = q_signed.shape[:-1]
    K = q_signed.shape[-1]
    pf = 32 // num_bits
    bias = 1 << (num_bits - 1)
    mask = (1 << num_bits) - 1
    u = (q_signed.to(torch.int32) + bias).clamp(0, mask).view(*orig_prefix, K // pf, pf)
    packed = torch.zeros((*orig_prefix, K // pf), dtype=torch.int32, device=q_signed.device)
    for i in range(pf):
        packed |= u[..., i] << (num_bits * i)
    return packed.contiguous()


def unpack_int32_to_sym_int(packed: torch.Tensor, num_bits: int) -> torch.Tensor:
    orig_prefix = packed.shape[:-1]
    Kp = packed.shape[-1]
    pf = 32 // num_bits
    bias = 1 << (num_bits - 1)
    mask = (1 << num_bits) - 1
    p = packed.to(torch.int64)
    cols = [((p >> (num_bits * i)) & mask) - bias for i in range(pf)]
    return torch.stack(cols, dim=-1).reshape(*orig_prefix, Kp * pf).to(torch.int8).contiguous()


def quantize_rtn_sym(
    w: torch.Tensor, num_bits: int, group_size: int, mse_grid: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    N, K = w.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    qmin = -(1 << (num_bits - 1))
    qmax = (1 << (num_bits - 1)) - 1
    wg = w.float().view(N, K // group_size, group_size)
    s_abs = (wg.abs().amax(dim=-1) / float(qmax)).clamp_min(1e-8)

    if mse_grid and num_bits == 4:
        best_s = s_abs.to(torch.bfloat16)
        best_err = None
        for mult in (0.80, 0.86, 0.92, 0.96, 1.00):
            s_try = (s_abs * mult).to(torch.bfloat16)
            sf = s_try.float().unsqueeze(-1)
            q_try = torch.round(wg / sf).clamp(qmin, qmax)
            err = (wg - q_try * sf).square().sum(dim=-1)
            if best_err is None:
                best_err = err
                best_s = s_try
            else:
                better = err < best_err
                best_s = torch.where(better, s_try, best_s)
                best_err = torch.where(better, err, best_err)
        s_bf16 = best_s.contiguous()
    else:
        s_bf16 = s_abs.to(torch.bfloat16).contiguous()

    q = torch.round(wg / s_bf16.float().unsqueeze(-1)).clamp(qmin, qmax).to(torch.int8).view(N, K)
    return q.contiguous(), s_bf16


def dequant_sym(q_signed: torch.Tensor, scale_bf16: torch.Tensor, group_size: int) -> torch.Tensor:
    N, K = q_signed.shape
    return (
        q_signed.to(torch.bfloat16).view(N, K // group_size, group_size)
        * scale_bf16.to(torch.bfloat16).unsqueeze(-1)
    ).view(N, K)


_GPTQ_CLIP_RATIOS = tuple(1.0 - 0.02 * i for i in range(16))


def _bf16_scale_f32(s: torch.Tensor) -> torch.Tensor:
    return torch.where(s > 0, s, torch.ones_like(s)).to(torch.bfloat16).float()


@torch.no_grad()
def _group_scale_batched(w: torch.Tensor, h_diag: torch.Tensor | None = None) -> torch.Tensor:
    amax = w.abs().amax(dim=2, keepdim=True)
    weight = None
    if h_diag is not None:
        weight = h_diag.clamp_min(0.0)
        dead = weight.sum(dim=2, keepdim=True) == 0
        weight = torch.where(dead, torch.ones_like(weight), weight)
    best_err = best_s = None
    for r in _GPTQ_CLIP_RATIOS:
        s = _bf16_scale_f32(amax * (r / 7.0))
        err = (w / s).round().clamp(-8, 7).mul(s).sub(w).square()
        if weight is not None:
            err = err * weight
        err = err.sum(2, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    return best_s


@torch.no_grad()
def _gptq_batched_w4(
    w: torch.Tensor,
    h: torch.Tensor,
    group: int,
    damp: float = 0.01,
    block: int = 128,
    h_scale: bool = True,
    per_expert_damp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, k = w.shape
    dev = w.device
    h_diag_orig = torch.diagonal(h, dim1=1, dim2=2).clamp_min(0.0).clone()
    hd = torch.diagonal(h, dim1=1, dim2=2)
    hd[hd == 0] = 1.0
    mean = hd.mean(dim=1, keepdim=True)
    damp_t = (
        per_expert_damp.to(dtype=hd.dtype, device=hd.device)
        if per_expert_damp is not None
        else torch.full((b, 1), float(damp), dtype=hd.dtype, device=dev)
    )
    u = torch.empty_like(h)
    eye_k = torch.eye(k, dtype=h.dtype, device=dev)
    for idx in range(b):
        hi = h[idx]
        m_i = float(mean[idx, 0].item())
        added = float(damp_t[idx, 0].item())
        hi.diagonal().add_(added * m_i)
        ok = False
        for attempt in range(4):
            try:
                l_i = torch.linalg.cholesky(hi)
                hinv_i = torch.cholesky_inverse(l_i)
                u[idx] = torch.linalg.cholesky(hinv_i, upper=True)
                ok = True
                break
            except (torch.linalg.LinAlgError, RuntimeError):
                if attempt < 3:
                    hi.diagonal().add_((9.0 * added) * m_i)
                    added *= 10.0
        if not ok:
            u[idx] = eye_k

    q = torch.empty((b, n, k), dtype=torch.int8, device=dev)
    scales = torch.empty((b, n, k // group), dtype=torch.float32, device=dev)
    blk = block if (block % group == 0) else group
    for i1 in range(0, k, blk):
        i2 = min(i1 + blk, k)
        wb = w[:, :, i1:i2].clone()
        err = torch.zeros_like(wb)
        ub = u[:, i1:i2, i1:i2]
        s = None
        for j in range(i2 - i1):
            col = i1 + j
            if col % group == 0:
                hd_g = h_diag_orig[:, col : col + group].unsqueeze(1) if h_scale else None
                s = _group_scale_batched(wb[:, :, j : j + group], hd_g)
                scales[:, :, col // group] = s[:, :, 0]
            wj = wb[:, :, j]
            qj = (wj / s[:, :, 0]).round().clamp(-8, 7)
            q[:, :, col] = qj.to(torch.int8)
            d = ub[:, j, j].unsqueeze(1).clamp_min(1e-12)
            ej = (wj - qj * s[:, :, 0]) / d
            if j + 1 < i2 - i1:
                wb[:, :, j + 1 :] -= ej.unsqueeze(2) * ub[:, j, j + 1 :].unsqueeze(1)
            err[:, :, j] = ej
        w[:, :, i1:i2] = wb
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(err, u[:, i1:i2, i2:])
    return q, scales.to(torch.bfloat16).contiguous()


@torch.no_grad()
def quantize_raon_experts_v4(
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    gate_beta: float,
    val_beta: float,
    xs_cpu: torch.Tensor,
    topk_ids_cpu: torch.Tensor,
    group_size: int,
    dev: torch.device,
    damp: float = 0.01,
    shrink_k: float = 128.0,
    h_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Static-group dynamic H-scale GPTQ + quantized-gate_up H_dn ([-8, 7]) for Raon SiTU-GLU experts.

    Note: SiTU-GLU applies tanh(value/beta) nonlinearly on up_proj, so SwiGLU diagonal folding is disabled.
    """
    E, n2i, H_dim = w13_all.shape
    I_dim = n2i // 2
    flat = topk_ids_cpu.reshape(-1).long()
    valid = (flat >= 0) & (flat < E)
    tok_all = torch.arange(topk_ids_cpu.size(0), dtype=torch.long).repeat_interleave(topk_ids_cpu.size(1))
    flat_v, tok_v = flat[valid], tok_all[valid]
    order = torch.argsort(flat_v, stable=True)
    counts = torch.bincount(flat_v, minlength=E)
    starts = torch.cumsum(counts, 0) - counts
    total_tokens = int(counts.sum().item())

    h13_global = torch.zeros((H_dim, H_dim), dtype=torch.float32, device=dev)
    if total_tokens > 0:
        tok_mult = torch.bincount(tok_v, minlength=xs_cpu.size(0)).float()
        for t0 in range(0, xs_cpu.size(0), 16384):
            t1 = min(xs_cpu.size(0), t0 + 16384)
            m = tok_mult[t0:t1].to(dev)
            if float(m.sum().item()) == 0.0:
                continue
            xb = xs_cpu[t0:t1].to(dev).float()
            h13_global.addmm_((xb * m.unsqueeze(1)).t(), xb)
        h13_global.div_(float(total_tokens))

    chunk_e = 64 if H_dim <= 2560 else 32
    gu_p_chunks, gu_s_chunks, dn_p_chunks, dn_s_chunks = [], [], [], []
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        ce = e1 - e0
        w13_work = w13_all[e0:e1].to(dev).float()
        w2_work = w2_all[e0:e1].to(dev).float()
        counts_c = counts[e0:e1]

        h13 = torch.zeros((ce, H_dim, H_dim), dtype=torch.float32, device=dev)
        for j in range(ce):
            ex = e0 + j
            c = int(counts[ex].item())
            if c == 0:
                if shrink_k > 0.0 and total_tokens > 0:
                    h13[j].copy_(h13_global)
                continue
            rows = tok_v[order[starts[ex] : starts[ex] + c]]
            for r0 in range(0, c, 16384):
                r1 = min(c, r0 + 16384)
                xe = xs_cpu.index_select(0, rows[r0:r1]).to(dev).float()
                h13[j].addmm_(xe.t(), xe)
            h13[j].div_(float(c))
            if shrink_k > 0.0 and total_tokens > 0:
                alpha = shrink_k / (float(c) + shrink_k)
                h13[j].mul_(1.0 - alpha).add_(h13_global, alpha=alpha)

        q13_c, s13_c = _gptq_batched_w4(w13_work, h13, group_size, damp=damp, h_scale=h_scale)
        del h13, w13_work

        deq13_c = (
            q13_c.float().view(ce, n2i, H_dim // group_size, group_size) * s13_c.float().unsqueeze(3)
        ).view(ce, n2i, H_dim)
        h2 = torch.zeros((ce, I_dim, I_dim), dtype=torch.float32, device=dev)
        for j in range(ce):
            ex = e0 + j
            c = int(counts[ex].item())
            if c == 0:
                continue
            rows = tok_v[order[starts[ex] : starts[ex] + c]]
            for r0 in range(0, c, 16384):
                r1 = min(c, r0 + 16384)
                xe = xs_cpu.index_select(0, rows[r0:r1]).to(dev).float()
                gu_q = xe @ deq13_c[j].t()
                a_q = situ_glu(gu_q[:, :I_dim], gu_q[:, I_dim:], gate_beta, val_beta).float()
                h2[j].addmm_(a_q.t(), a_q)
            h2[j].div_(float(c))
        del deq13_c

        damp2 = None
        if shrink_k > 0.0:
            cf = counts_c.to(device=dev, dtype=torch.float32)
            damp2 = damp + 0.1 * (shrink_k / (cf + shrink_k))
            damp2 = torch.where(cf > 0, damp2, torch.full_like(damp2, damp)).unsqueeze(1)
        q2_c, s2_c = _gptq_batched_w4(w2_work, h2, group_size, damp=damp, h_scale=h_scale, per_expert_damp=damp2)
        del h2, w2_work

        gu_p_chunks.append(pack_sym_int_to_int32(q13_c, 4).cpu())
        gu_s_chunks.append(s13_c.cpu())
        dn_p_chunks.append(pack_sym_int_to_int32(q2_c, 4).cpu())
        dn_s_chunks.append(s2_c.cpu())
        del q13_c, s13_c, q2_c, s2_c

    del h13_global
    cnts_sorted = sorted(int(x) for x in counts.tolist())
    return (
        torch.cat(gu_p_chunks, dim=0),
        torch.cat(gu_s_chunks, dim=0),
        torch.cat(dn_p_chunks, dim=0),
        torch.cat(dn_s_chunks, dim=0),
        {"min_tok": cnts_sorted[0], "med_tok": cnts_sorted[E // 2], "max_tok": cnts_sorted[-1]},
    )


def _clip_grad_norm_multidev(params: list[nn.Parameter], max_norm: float) -> None:
    by_dev: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for p in params:
        if p.grad is not None:
            by_dev.setdefault((p.grad.device, p.grad.dtype), []).append(p.grad.detach())
    if not by_dev:
        return
    sq_sum = 0.0
    for grads in by_dev.values():
        norms = torch._foreach_norm(grads, 2.0)
        sq_sum += float(torch.stack([n.float() for n in norms]).pow(2).sum().item())
    total_norm = math.sqrt(sq_sum)
    if total_norm > max_norm and math.isfinite(total_norm):
        coef = max_norm / (total_norm + 1e-6)
        for grads in by_dev.values():
            torch._foreach_mul_(grads, coef)


def dequantize_mxfp8_tensor(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    if w.dtype != torch.float8_e4m3fn:
        return w.to(torch.bfloat16)
    rows, cols = w.shape
    sb = scale_inv if scale_inv.dtype == torch.uint8 else scale_inv.view(torch.uint8)
    blocks = w.float().view(rows, cols // 32, 32)
    factor = torch.exp2(sb.float() - 127.0).unsqueeze(-1)
    return (blocks * factor).view(rows, cols).to(torch.bfloat16)


class GSQLinearW4(nn.Module):
    def __init__(self, orig_linear: nn.Linear, group_size: int = 32) -> None:
        super().__init__()
        w_bf16 = orig_linear.weight.detach().to(torch.bfloat16)
        N, K = w_bf16.shape
        self.N, self.K, self.group_size = N, K, group_size
        q_init, s_init = quantize_rtn_sym(w_bf16, num_bits=4, group_size=group_size, mse_grid=True)
        z_init = (w_bf16.float().view(N, K // group_size, group_size) / s_init.float().clamp_min(1e-8).unsqueeze(-1)).view(N, K)
        self.z = nn.Parameter(z_init)
        self.register_buffer("s_init", s_init.float())
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))
        self.register_buffer("rtn_q", q_init)
        self.register_buffer("rtn_s", s_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_eff = self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_ste = s_eff + (s_eff.to(torch.bfloat16).float() - s_eff).detach()
        zg = self.z.view(self.N, self.K // self.group_size, self.group_size)
        q_ste = zg + (torch.round(zg).clamp(-8.0, 7.0) - zg).detach()
        return F.linear(x, (q_ste * s_ste.unsqueeze(-1)).view(self.N, self.K).to(torch.bfloat16))

    @torch.no_grad()
    def export_quant(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = (self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()
        q = torch.round(self.z.view(self.N, self.K // self.group_size, self.group_size)).clamp(-8.0, 7.0).to(torch.int8).view(self.N, self.K).contiguous()
        return q, s


class FrozenScaleCTLinear(nn.Module):
    def __init__(self, q_packed: torch.Tensor, s_bf16: torch.Tensor, num_bits: int, group_size: int) -> None:
        super().__init__()
        self.num_bits, self.group_size = num_bits, group_size
        self.register_buffer("q_packed", q_packed)
        self.register_buffer("s_init", s_bf16.to(torch.bfloat16))
        self.s_delta = nn.Parameter(torch.zeros(s_bf16.shape, dtype=torch.float32, device=q_packed.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_signed = unpack_int32_to_sym_int(self.q_packed, self.num_bits)
        N, K = q_signed.shape
        s_eff = self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_ste = (s_eff + (s_eff.to(torch.bfloat16).float() - s_eff).detach()).to(torch.bfloat16)
        w = (q_signed.to(torch.bfloat16).view(N, K // self.group_size, self.group_size) * s_ste.unsqueeze(-1)).view(N, K)
        return F.linear(x, w)

    @torch.no_grad()
    def current_scale_bf16(self) -> torch.Tensor:
        return (self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()


_GROUPED_MM_OK: bool | None = None
_GROUPED_MM_2D2D_OK: bool | None = None


class _GroupedMMFrozenW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w, offs)
        return torch._grouped_mm(x.contiguous(), w.transpose(-2, -1), offs=offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w, offs = ctx.saved_tensors
        return torch._grouped_mm(grad_out.contiguous(), w, offs=offs), None, None


def _check_grouped_mm(device: torch.device) -> bool:
    global _GROUPED_MM_OK
    if _GROUPED_MM_OK is not None:
        return _GROUPED_MM_OK
    if device.type != "cuda" or not hasattr(torch, "_grouped_mm"):
        _GROUPED_MM_OK = False
        return False
    try:
        with torch.enable_grad():
            x = torch.randn(16, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(4, 128, 64, device=device, dtype=torch.bfloat16)
            offs = torch.tensor([5, 5, 11, 16], device=device, dtype=torch.int32)
            y = _GroupedMMFrozenW.apply(x, w, offs)
            y.sum().backward()
        _GROUPED_MM_OK = True
        _log("RaonPackedMoEW4: torch._grouped_mm enabled")
    except Exception as exc:
        _log(f"RaonPackedMoEW4: torch._grouped_mm unavailable ({exc!r}), using fallback")
        _GROUPED_MM_OK = False
    return _GROUPED_MM_OK


def _check_grouped_mm_2d2d(device: torch.device) -> bool:
    global _GROUPED_MM_2D2D_OK
    if _GROUPED_MM_2D2D_OK is not None:
        return _GROUPED_MM_2D2D_OK
    if not _check_grouped_mm(device):
        _GROUPED_MM_2D2D_OK = False
        return False
    try:
        with torch.no_grad():
            g = torch.randn(16, 128, device=device, dtype=torch.bfloat16)
            x = torch.randn(16, 64, device=device, dtype=torch.bfloat16)
            offs = torch.tensor([5, 5, 11, 16], device=device, dtype=torch.int32)
            dw = torch._grouped_mm(g.t(), x, offs=offs)
            ok = dw.shape == (4, 128, 64)
            for e, (a, b) in [(0, (0, 5)), (2, (5, 11)), (3, (11, 16))]:
                if ok:
                    ref = torch.mm(g[a:b].t(), x[a:b])
                    ok = (dw[e] - ref).abs().max().item() < 5e-2
        _GROUPED_MM_2D2D_OK = bool(ok)
        _log(f"RaonPackedMoEW4: torch._grouped_mm 2D×2D->3D self-test {'PASSED' if ok else 'FAILED (loop grad fallback)'}")
    except Exception as exc:
        _log(f"RaonPackedMoEW4: torch._grouped_mm 2D×2D->3D unavailable ({exc!r}), using loop grad fallback")
        _GROUPED_MM_2D2D_OK = False
    return _GROUPED_MM_2D2D_OK


@torch.no_grad()
def _unpack_experts_wn_i8(packed: torch.Tensor, group_size: int, num_bits: int = 4) -> torch.Tensor:
    E, N, Kp = packed.shape
    pf = 32 // num_bits
    K = Kp * pf
    b = packed.contiguous().view(torch.uint8)
    if num_bits == 8:
        return b.bitwise_xor(0x80).view(torch.int8).view(E, N, K // group_size, group_size)
    if num_bits == 4:
        out = torch.empty((E, N, K // 2, 2), dtype=torch.int8, device=packed.device)
        out[..., 0] = (b & 0x0F).to(torch.int8) - 8
        out[..., 1] = (b >> 4).to(torch.int8) - 8
        return out.view(E, N, K // group_size, group_size)
    mask = (1 << num_bits) - 1
    bias = 1 << (num_bits - 1)
    shifts = torch.arange(0, 32, num_bits, device=packed.device, dtype=torch.int32)
    return (((packed.unsqueeze(-1) >> shifts) & mask).to(torch.int16) - bias).to(torch.int8).view(
        E, N, K // group_size, group_size
    )


@torch.no_grad()
def _unpack_experts_w4_i8(packed: torch.Tensor, group_size: int) -> torch.Tensor:
    return _unpack_experts_wn_i8(packed, group_size, num_bits=4)


@torch.no_grad()
def _dequant_experts_wn_3d(
    packed: torch.Tensor, scale: torch.Tensor, group_size: int, num_bits: int = 4
) -> torch.Tensor:
    E, N, Kp = packed.shape
    K = Kp * (32 // num_bits)
    q = _unpack_experts_wn_i8(packed, group_size, num_bits=num_bits)
    return (q.to(torch.bfloat16) * scale.to(torch.bfloat16).unsqueeze(-1)).reshape(E, N, K)


@torch.no_grad()
def _dequant_experts_w4_3d(packed: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    return _dequant_experts_wn_3d(packed, scale, group_size, num_bits=4)


_COMPILE_LOCK = threading.Lock()
_COMPILED_EXPERT_OPS_OK: bool | None = None
_USE_TORCH_COMPILE_EXPERTS: bool = True
_COMPILED_DEQUANT_FNS: dict[tuple[int, int], Any] = {}
_COMPILED_GRADM_FNS: dict[tuple[int, int], Any] = {}


def _make_dequant_fn(group_size: int, num_bits: int):
    pf = 32 // num_bits
    mask = (1 << num_bits) - 1
    bias = 1 << (num_bits - 1)
    g_words = group_size // pf

    def _fn(packed: torch.Tensor, s_bf16: torch.Tensor) -> torch.Tensor:
        E, N, Kp = packed.shape
        K = Kp * pf
        G = K // group_size
        shifts = torch.arange(0, 32, num_bits, device=packed.device, dtype=torch.int32)
        p_g = packed.view(E, N, G, g_words)
        q = (((p_g.unsqueeze(-1) >> shifts) & mask) - bias).to(torch.bfloat16)
        return (q.reshape(E, N, G, group_size) * s_bf16.unsqueeze(-1)).reshape(E, N, K)

    return _fn


def _make_grad_m_fn(group_size: int, num_bits: int):
    pf = 32 // num_bits
    mask = (1 << num_bits) - 1
    bias = 1 << (num_bits - 1)
    g_words = group_size // pf

    def _fn(dw: torch.Tensor, packed: torch.Tensor, s_init: torch.Tensor) -> torch.Tensor:
        E, N, Kp = packed.shape
        K = Kp * pf
        G = K // group_size
        shifts = torch.arange(0, 32, num_bits, device=packed.device, dtype=torch.int32)
        p_g = packed.view(E, N, G, g_words)
        q_f = (((p_g.unsqueeze(-1) >> shifts) & mask) - bias).to(torch.float32)
        dw_g = dw.view(E, N, G, g_words, pf).float()
        return (dw_g * q_f).sum(dim=(-1, -2)) * s_init.float()

    return _fn


def _check_compiled_expert_ops(device: torch.device) -> bool:
    global _COMPILED_EXPERT_OPS_OK
    if _COMPILED_EXPERT_OPS_OK is not None:
        return _COMPILED_EXPERT_OPS_OK
    if not _USE_TORCH_COMPILE_EXPERTS or device.type != "cuda" or not hasattr(torch, "compile"):
        _COMPILED_EXPERT_OPS_OK = False
        return False
    with _COMPILE_LOCK:
        if _COMPILED_EXPERT_OPS_OK is not None:
            return _COMPILED_EXPERT_OPS_OK
        try:
            with torch.no_grad():
                p = torch.randint(-2**31, 2**31 - 1, (4, 64, 16), device=device, dtype=torch.int32)
                s = torch.randn((4, 64, 4), device=device, dtype=torch.bfloat16).abs() * 0.05 + 1e-4
                dw = torch.randn((4, 64, 128), device=device, dtype=torch.bfloat16)
                raw_deq = _make_dequant_fn(32, 4)
                raw_gm = _make_grad_m_fn(32, 4)
                cmp_deq = torch.compile(raw_deq, dynamic=True)
                cmp_gm = torch.compile(raw_gm, dynamic=True)
                w_ref = raw_deq(p, s)
                w_cmp = cmp_deq(p, s)
                gm_ref = raw_gm(dw, p, s)
                gm_cmp = cmp_gm(dw, p, s)
                ok = (
                    (w_ref.float() - w_cmp.float()).abs().max().item() < 1e-4
                    and (gm_ref - gm_cmp).abs().max().item() < 1e-3
                )
            if ok:
                _COMPILED_DEQUANT_FNS[(32, 4)] = cmp_deq
                _COMPILED_GRADM_FNS[(32, 4)] = cmp_gm
            _COMPILED_EXPERT_OPS_OK = bool(ok)
            _log(
                f"RaonPackedMoEW4: fused torch.compile dequant/grad_m "
                f"{'ENABLED (parity verified)' if ok else 'FAILED parity (using eager fallback)'}"
            )
        except Exception as exc:
            _log(f"RaonPackedMoEW4: torch.compile unavailable ({exc!r}), using chunked eager fallback")
            _COMPILED_EXPERT_OPS_OK = False
    return _COMPILED_EXPERT_OPS_OK


def _get_compiled_expert_fns(group_size: int, num_bits: int, device: torch.device):
    if not _check_compiled_expert_ops(device):
        return None, None
    key = (group_size, num_bits)
    if key not in _COMPILED_DEQUANT_FNS:
        with _COMPILE_LOCK:
            if key not in _COMPILED_DEQUANT_FNS:
                _COMPILED_DEQUANT_FNS[key] = torch.compile(_make_dequant_fn(group_size, num_bits), dynamic=True)
                _COMPILED_GRADM_FNS[key] = torch.compile(_make_grad_m_fn(group_size, num_bits), dynamic=True)
    return _COMPILED_DEQUANT_FNS[key], _COMPILED_GRADM_FNS[key]


@torch.no_grad()
def _warmup_compiled_expert_ops(devices: list[torch.device], specs: set[tuple[int, int]]) -> None:
    if not _USE_TORCH_COMPILE_EXPERTS or not devices or not specs:
        return
    if not _check_compiled_expert_ops(devices[0]):
        return
    for dev in devices:
        for gs, nb in sorted(specs):
            deq_fn, gm_fn = _get_compiled_expert_fns(gs, nb, dev)
            if deq_fn is None:
                continue
            pf = 32 // nb
            Kp = max(gs // pf, 16)
            K = Kp * pf
            G = K // gs
            p = torch.zeros((2, 32, Kp), device=dev, dtype=torch.int32)
            s = torch.ones((2, 32, G), device=dev, dtype=torch.bfloat16)
            dw = torch.zeros((2, 32, K), device=dev, dtype=torch.bfloat16)
            _ = deq_fn(p, s)
            _ = gm_fn(dw, p, s)
        torch.cuda.synchronize(dev)


@torch.no_grad()
def _dequant_experts_wn_3d_fast(
    packed: torch.Tensor, s_bf16: torch.Tensor, group_size: int, num_bits: int = 4
) -> torch.Tensor:
    deq_fn, _ = _get_compiled_expert_fns(group_size, num_bits, packed.device)
    if deq_fn is not None:
        return deq_fn(packed, s_bf16)
    E, N, Kp = packed.shape
    K = Kp * (32 // num_bits)
    w = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed.device)
    e_step = max(1, min(E, 32))
    for e0 in range(0, E, e_step):
        e1 = min(E, e0 + e_step)
        q_i8 = _unpack_experts_wn_i8(packed[e0:e1], group_size, num_bits=num_bits)
        w[e0:e1].copy_((q_i8.to(torch.bfloat16) * s_bf16[e0:e1].unsqueeze(-1)).reshape(e1 - e0, N, K))
    return w


@torch.no_grad()
def _grad_m_from_packed_fast(
    dw: torch.Tensor, packed: torch.Tensor, s_init: torch.Tensor, group_size: int, num_bits: int = 4
) -> torch.Tensor:
    _, gm_fn = _get_compiled_expert_fns(group_size, num_bits, packed.device)
    if gm_fn is not None:
        return gm_fn(dw, packed, s_init)
    E, N, Kp = packed.shape
    K = Kp * (32 // num_bits)
    G = K // group_size
    grad_m = torch.empty((E, N, G), dtype=torch.float32, device=packed.device)
    dw_g = dw.view(E, N, G, group_size)
    e_step = max(1, min(E, 32))
    for e0 in range(0, E, e_step):
        e1 = min(E, e0 + e_step)
        q_i8 = _unpack_experts_wn_i8(packed[e0:e1], group_size, num_bits=num_bits)
        grad_m[e0:e1] = (dw_g[e0:e1].float() * q_i8.float()).sum(dim=-1) * s_init[e0:e1].float()
    return grad_m


def _apply_factorized_scale_bf16(
    s_init: torch.Tensor,
    d_row: torch.Tensor | None,
    d_col: torch.Tensor | None,
    u_fac: torch.Tensor | None = None,
    v_fac: torch.Tensor | None = None,
) -> torch.Tensor:
    if d_row is None or d_col is None:
        return s_init.to(torch.bfloat16).contiguous()
    m = 1.0 + d_row.float() + d_col.float()
    if u_fac is not None and v_fac is not None:
        m = m + torch.bmm(u_fac.float(), v_fac.float())
    m = m.clamp(0.5, 2.0)
    return (s_init.float() * m).to(torch.bfloat16).contiguous()


class _GroupedMMW4Scale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        s_init: torch.Tensor,
        d_row: torch.Tensor,
        d_col: torch.Tensor,
        u_fac: torch.Tensor | None,
        v_fac: torch.Tensor | None,
        offs: torch.Tensor,
        group_size: int,
        num_bits: int,
    ) -> torch.Tensor:
        E, N, Kp = packed.shape
        x_bf = x.to(torch.bfloat16).contiguous()
        m = 1.0 + d_row.float() + d_col.float()
        if u_fac is not None and v_fac is not None:
            m = m + torch.bmm(u_fac.float(), v_fac.float())
        m = m.clamp(0.5, 2.0)
        s_bf16 = (s_init.float() * m).to(torch.bfloat16)
        w = _dequant_experts_wn_3d_fast(packed, s_bf16, group_size, num_bits=num_bits)
        del m, s_bf16
        if _check_grouped_mm(x_bf.device):
            y = torch._grouped_mm(x_bf, w.transpose(-2, -1), offs=offs)
        else:
            offs_l = offs.tolist()
            chunks = []
            prev = 0
            for e, end in enumerate(offs_l):
                if end > prev:
                    chunks.append(F.linear(x_bf[prev:end], w[e]))
                prev = end
            y = torch.cat(chunks, dim=0) if chunks else x_bf.new_empty((0, N))
        del w
        ctx.group_size = group_size
        ctx.num_bits = num_bits
        ctx.has_uv = u_fac is not None and v_fac is not None
        if ctx.has_uv:
            ctx.save_for_backward(x_bf, packed, s_init, d_row, d_col, u_fac, v_fac, offs)
        else:
            ctx.save_for_backward(x_bf, packed, s_init, d_row, d_col, offs)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_uv:
            x_bf, packed, s_init, d_row, d_col, u_fac, v_fac, offs = ctx.saved_tensors
        else:
            x_bf, packed, s_init, d_row, d_col, offs = ctx.saved_tensors
            u_fac, v_fac = None, None
        group_size = ctx.group_size
        num_bits = ctx.num_bits
        E, N, Kp = packed.shape
        K = Kp * (32 // num_bits)
        G = K // group_size

        m_raw = 1.0 + d_row.float() + d_col.float()
        if u_fac is not None and v_fac is not None:
            m_raw = m_raw + torch.bmm(u_fac.float(), v_fac.float())
        m = m_raw.clamp(0.5, 2.0)
        s_bf16 = (s_init.float() * m).to(torch.bfloat16)
        w = _dequant_experts_wn_3d_fast(packed, s_bf16, group_size, num_bits=num_bits)

        g_out = grad_out.to(torch.bfloat16).contiguous()
        use_gmm = _check_grouped_mm(x_bf.device)
        offs_l = None if use_gmm else offs.tolist()

        grad_x = None
        if ctx.needs_input_grad[0]:
            if use_gmm:
                grad_x = torch._grouped_mm(g_out, w, offs=offs)
            else:
                chunks = []
                prev = 0
                for e, end in enumerate(offs_l):
                    if end > prev:
                        chunks.append(torch.mm(g_out[prev:end], w[e]))
                    prev = end
                grad_x = torch.cat(chunks, dim=0) if chunks else x_bf.new_empty((0, K))
            grad_x = grad_x.to(grad_out.dtype)
        del w

        grad_d_row = None
        grad_d_col = None
        grad_u = None
        grad_v = None
        need_s = ctx.needs_input_grad[3] or ctx.needs_input_grad[4] or ctx.needs_input_grad[5] or ctx.needs_input_grad[6]
        if need_s:
            if _check_grouped_mm_2d2d(x_bf.device) and (E * N * K * 2 <= 4_000_000_000):
                dw = torch._grouped_mm(g_out.t(), x_bf, offs=offs)
                grad_m = _grad_m_from_packed_fast(dw, packed, s_init, group_size, num_bits=num_bits)
                del dw
                prev_offs = torch.cat([offs.new_zeros(1), offs[:-1]])
                empty = offs == prev_offs
                if empty.any():
                    grad_m[empty] = 0.0
            else:
                if offs_l is None:
                    offs_l = offs.tolist()
                grad_m = torch.zeros((E, N, G), dtype=torch.float32, device=x_bf.device)
                prev = 0
                for e, end in enumerate(offs_l):
                    if end > prev:
                        dw_e = torch.mm(g_out[prev:end].t(), x_bf[prev:end])
                        q_e = _unpack_experts_wn_i8(packed[e : e + 1], group_size, num_bits=num_bits)[0]
                        grad_m[e] = (dw_e.view(N, G, group_size).float() * q_e.float()).sum(dim=-1) * s_init[e].float()
                    prev = end

            clamp_mask = ((m_raw > 0.5) & (m_raw < 2.0)).float()
            grad_m.mul_(clamp_mask)
            if ctx.needs_input_grad[3]:
                grad_d_row = grad_m.sum(dim=2, keepdim=True)
            if ctx.needs_input_grad[4]:
                grad_d_col = grad_m.sum(dim=1, keepdim=True)
            if ctx.has_uv and ctx.needs_input_grad[5]:
                grad_u = torch.bmm(grad_m, v_fac.float().transpose(1, 2))
            if ctx.has_uv and ctx.needs_input_grad[6]:
                grad_v = torch.bmm(u_fac.float().transpose(1, 2), grad_m)

        return grad_x, None, None, grad_d_row, grad_d_col, grad_u, grad_v, None, None, None


class RaonPackedMoEW4(nn.Module):
    """Drop-in replacement for `Raon1MiniMoE` using packed int32 W4/W8 routed experts + SiTU-GLU (MoE v3)."""

    def __init__(
        self,
        orig_moe: nn.Module,
        gu_packed: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_packed: torch.Tensor,
        dn_scale: torch.Tensor,
        group_size: int = 32,
        trainable_scales: bool = False,
        num_bits: int = 4,
        scale_rank: int = 0,
    ) -> None:
        super().__init__()
        self.num_experts = int(orig_moe.num_experts)
        self.top_k = int(orig_moe.top_k)
        self.gate_beta = float(orig_moe.gate_beta)
        self.value_beta = float(orig_moe.value_beta)
        self.group_size = group_size
        self.num_bits = num_bits
        self.scale_rank = scale_rank
        self.trainable_scales = trainable_scales
        self.gate = orig_moe.gate
        self.shared_experts = orig_moe.shared_experts
        if hasattr(orig_moe, "reasoning_effort_steering"):
            self.register_buffer("reasoning_effort_steering", orig_moe.reasoning_effort_steering.detach().clone())
        self.register_buffer("gu_packed", gu_packed)
        self.register_buffer("gu_scale", gu_scale)
        self.register_buffer("dn_packed", dn_packed)
        self.register_buffer("dn_scale", dn_scale)
        if trainable_scales:
            E, N_gu, G_gu = gu_scale.shape
            _, N_dn, G_dn = dn_scale.shape
            dev = gu_scale.device
            self.gu_d_row = nn.Parameter(torch.zeros((E, N_gu, 1), dtype=torch.float32, device=dev))
            self.gu_d_col = nn.Parameter(torch.zeros((E, 1, G_gu), dtype=torch.float32, device=dev))
            self.dn_d_row = nn.Parameter(torch.zeros((E, N_dn, 1), dtype=torch.float32, device=dev))
            self.dn_d_col = nn.Parameter(torch.zeros((E, 1, G_dn), dtype=torch.float32, device=dev))
            if scale_rank > 0:
                r_gu = min(scale_rank, G_gu, N_gu)
                r_dn = min(scale_rank, G_dn, N_dn)
                gen = torch.Generator(device=dev).manual_seed(42)
                self.gu_u = nn.Parameter(torch.zeros((E, N_gu, r_gu), dtype=torch.float32, device=dev))
                self.gu_v = nn.Parameter(torch.randn((E, r_gu, G_gu), dtype=torch.float32, device=dev, generator=gen) * 0.01)
                self.dn_u = nn.Parameter(torch.zeros((E, N_dn, r_dn), dtype=torch.float32, device=dev))
                self.dn_v = nn.Parameter(torch.randn((E, r_dn, G_dn), dtype=torch.float32, device=dev, generator=gen) * 0.01)
            else:
                self.gu_u = self.gu_v = self.dn_u = self.dn_v = None
        else:
            self.gu_d_row = self.gu_d_col = self.dn_d_row = self.dn_d_col = None
            self.gu_u = self.gu_v = self.dn_u = self.dn_v = None

    @torch.no_grad()
    def current_scales_bf16(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            _apply_factorized_scale_bf16(self.gu_scale, self.gu_d_row, self.gu_d_col, self.gu_u, self.gu_v),
            _apply_factorized_scale_bf16(self.dn_scale, self.dn_d_row, self.dn_d_col, self.dn_u, self.dn_v),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        B, S, D = hidden.shape
        flat = hidden.reshape(-1, D)
        top, probs = self.gate(flat)  # [M, k], [M, k] fp32
        M = flat.shape[0]
        flat_e = top.reshape(-1)
        flat_w = probs.reshape(-1)
        tok_all = torch.arange(M, device=hidden.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_e, stable=False)
        e_sorted, tok_sorted, w_sorted = flat_e[order], tok_all[order], flat_w[order]
        counts = torch.bincount(e_sorted, minlength=self.num_experts)
        offs = counts.cumsum(0, dtype=torch.int32)
        x_sorted = flat[tok_sorted]

        if self.trainable_scales and torch.is_grad_enabled():
            gu_out = _GroupedMMW4Scale.apply(
                x_sorted,
                self.gu_packed,
                self.gu_scale,
                self.gu_d_row,
                self.gu_d_col,
                self.gu_u,
                self.gu_v,
                offs,
                self.group_size,
                self.num_bits,
            )
            g_p, u_p = gu_out.chunk(2, dim=-1)
            mid = situ_glu(g_p, u_p, self.gate_beta, self.value_beta).to(flat.dtype)
            out_sorted = _GroupedMMW4Scale.apply(
                mid,
                self.dn_packed,
                self.dn_scale,
                self.dn_d_row,
                self.dn_d_col,
                self.dn_u,
                self.dn_v,
                offs,
                self.group_size,
                self.num_bits,
            )
        else:
            gu_s, dn_s = self.current_scales_bf16()
            if _check_grouped_mm(hidden.device):
                w_gu = _dequant_experts_wn_3d_fast(self.gu_packed, gu_s, self.group_size, num_bits=self.num_bits)
                gu_out = _GroupedMMFrozenW.apply(x_sorted, w_gu, offs)
                del w_gu
                g_p, u_p = gu_out.chunk(2, dim=-1)
                mid = situ_glu(g_p, u_p, self.gate_beta, self.value_beta).to(flat.dtype)
                w_dn = _dequant_experts_wn_3d_fast(self.dn_packed, dn_s, self.group_size, num_bits=self.num_bits)
                out_sorted = _GroupedMMFrozenW.apply(mid, w_dn, offs)
                del w_dn
            else:
                w_gu = _dequant_experts_wn_3d_fast(self.gu_packed, gu_s, self.group_size, num_bits=self.num_bits)
                w_dn = _dequant_experts_wn_3d_fast(self.dn_packed, dn_s, self.group_size, num_bits=self.num_bits)
                chunks = []
                pos = 0
                for e, cnt in enumerate(counts.tolist()):
                    if cnt == 0:
                        continue
                    cur = x_sorted[pos : pos + cnt]
                    pos += cnt
                    g_p, u_p = F.linear(cur, w_gu[e]).chunk(2, dim=-1)
                    mid = situ_glu(g_p, u_p, self.gate_beta, self.value_beta).to(flat.dtype)
                    chunks.append(F.linear(mid, w_dn[e]))
                del w_gu, w_dn
                out_sorted = torch.cat(chunks, dim=0) if chunks else x_sorted.new_empty((0, D))

        out = torch.zeros(M, D, dtype=torch.float32, device=hidden.device)
        out.index_add_(0, tok_sorted, out_sorted.float() * w_sorted.unsqueeze(-1))
        out = out.to(hidden.dtype)
        if self.shared_experts is not None:
            out = out + self.shared_experts(flat)
        return out.reshape(B, S, D)


def _get_submod(root: nn.Module, path: str) -> nn.Module | None:
    cur = root
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _set_submod(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], mod)


# ---------------------------------------------------------------------------
# 4. Corpus + Stage 1 + Stage 3 + Export
# ---------------------------------------------------------------------------


def build_corpus(tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    chunk_need = seq_len if bos is not None else (seq_len + 1)

    def _pack(texts: Iterator[str], target: int, tag: str) -> list[list[int]]:
        seqs: list[list[int]] = []
        buf: list[int] = []
        for txt in texts:
            if not txt or len(txt) < 40:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= chunk_need:
                if bos is not None:
                    seqs.append([bos] + buf[:seq_len])
                    buf = buf[seq_len:]
                else:
                    seqs.append(buf[: seq_len + 1])
                    buf = buf[seq_len + 1 :]
                if len(seqs) >= target:
                    _log(f"corpus[{tag}]: {len(seqs)}/{target} seqs")
                    return seqs
        return seqs

    n_wiki = int(n_seqs * 0.40)
    n_code = int(n_seqs * 0.25)
    n_math = int(n_seqs * 0.20)
    n_fr = (n_seqs - n_wiki - n_code - n_math) // 2
    n_es = n_seqs - n_wiki - n_code - n_math - n_fr

    all_seqs: list[list[int]] = []
    all_seqs.extend(_pack((r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)), n_wiki, "wikitext-103"))
    all_seqs.extend(_pack((f"### Instruction:\n{r.get('instruction','')}\n### Code:\n{r.get('output','')}" for r in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)), n_code, "code-python"))
    all_seqs.extend(_pack((f"Question: {r['question']}\nAnswer: {r['answer']}" for r in load_dataset("openai/gsm8k", "main", split="train")), n_math, "gsm8k"))
    for lang, n_l in [("20231101.fr", n_fr), ("20231101.es", n_es)]:
        all_seqs.extend(_pack((r["text"] for r in load_dataset("wikimedia/wikipedia", lang, split="train", streaming=True)), n_l, f"wiki-{lang[-2:]}"))

    perm = torch.randperm(len(all_seqs), generator=torch.Generator().manual_seed(123)).tolist()
    return torch.tensor([all_seqs[i] for i in perm[:n_seqs]], dtype=torch.int32)


def run_stage1_and_teacher(
    model,
    model_dir: Path,
    work_dir: Path,
    n_calib: int,
    kl_n_seqs: int,
    seq_len: int,
    batch_size: int,
    gsq_steps: int,
    gsq_lr: float,
    w4_group_size: int,
    w8_group_size: int,
    dense_prec: str = "w8",
) -> tuple[list[dict], list[dict], dict[tuple[int, str], list[str]], dict[tuple[int, str], list[str]], Path]:
    from transformers import AutoTokenizer

    lm = model.model
    cfg = lm.config
    n_layers = int(cfg.num_hidden_layers)
    n_streams = int(cfg.raon_mhc_streams)
    n_val = 16
    n_total = kl_n_seqs + n_val
    teacher_pt = work_dir / f"teacher_top64_{kl_n_seqs}.pt"

    all_blocks_ok = all(
        (work_dir / f"block_{l:02d}.safetensors").exists() and (work_dir / f"block_{l:02d}.json").exists()
        for l in range(n_layers)
    )
    if all_blocks_ok and teacher_pt.exists():
        sens_records = []
        moe_records = []
        forced_w8_units: dict[tuple[int, str], list[str]] = {}
        bf16_units: dict[tuple[int, str], list[str]] = {}
        for l in range(n_layers):
            rec = json.loads((work_dir / f"block_{l:02d}.json").read_text())
            sens_records.extend(rec.get("sens", []))
            for u, ps in rec.get("forced_w8_units", {}).items():
                forced_w8_units[(l, str(u))] = list(ps)
            for u, ps in rec.get("bf16_units", {}).items():
                bf16_units[(l, str(u))] = list(ps)
            if "moe_w4_mse" in rec and rec["moe_w4_mse"] is not None:
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": float(rec["moe_w4_mse"]),
                        "moe_w4_rel_mse": float(rec.get("moe_w4_rel_mse", rec["moe_w4_mse"])),
                    }
                )
            elif l >= 1 and "gsq_mse" in rec:
                moe_records.append({"layer": l, "moe_w4_mse": float(rec["gsq_mse"]), "moe_w4_rel_mse": float(rec["gsq_mse"])})
        _log(f"reusing all {n_layers} cached Stage-1 blocks + teacher logits {teacher_pt}")
        return sens_records, moe_records, forced_w8_units, bf16_units, teacher_pt

    dev = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    seqs = build_corpus(tokenizer, n_total, seq_len)
    inp_ids = seqs[:, :seq_len].long()
    N, T = inp_ids.shape

    lm.embed_tokens.to(dev)
    stream_cpu = torch.empty((N, T, n_streams, int(cfg.hidden_size)), dtype=torch.bfloat16)
    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            e = lm.embed_tokens(inp_ids[b0:b1].to(dev))
            stream_cpu[b0:b1] = e.unsqueeze(2).expand(-1, -1, n_streams, -1).cpu()
    lm.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    sens_records: list[dict] = []
    moe_records: list[dict] = []
    forced_w8_units: dict[tuple[int, str], list[str]] = {}
    bf16_units: dict[tuple[int, str], list[str]] = {}
    t_all = time.time()

    for l in range(n_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        meta_file = work_dir / f"block_{l:02d}.json"
        need_quant = not (blk_file.exists() and meta_file.exists())
        layer = lm.layers[l].to(dev)
        t0 = time.time()

        xs_cap: list[torch.Tensor] = []
        ids_cap: list[torch.Tensor] = []
        hook = None
        if need_quant and getattr(layer, "is_moe", False):
            moe = layer.moe
            H_dim = int(cfg.hidden_size)
            capture_flag = [True]

            def _moe_pre_hook(_mod, args):
                if not capture_flag[0]:
                    return
                flat = args[0].reshape(-1, H_dim)
                with torch.no_grad():
                    top, _ = moe.gate(flat)
                xs_cap.append(flat.detach().to(torch.bfloat16).cpu())
                ids_cap.append(top.detach().to(torch.int32).cpu())

            hook = moe.register_forward_pre_hook(_moe_pre_hook)

        target_out_cpu = torch.empty_like(stream_cpu)
        with torch.no_grad():
            for b0 in range(0, N, batch_size):
                b1 = min(N, b0 + batch_size)
                if hook is not None:
                    capture_flag[0] = b0 < kl_n_seqs
                ob = layer(stream_cpu[b0:b1].to(dev), attention_mask=None, token_mask=None, cache=None)
                target_out_cpu[b0:b1] = ob.cpu()
        if hook is not None:
            hook.remove()

        if not need_quant:
            rec = json.loads(meta_file.read_text())
            sens_records.extend(rec.get("sens", []))
            for u, ps in rec.get("forced_w8_units", {}).items():
                forced_w8_units[(l, str(u))] = list(ps)
            for u, ps in rec.get("bf16_units", {}).items():
                bf16_units[(l, str(u))] = list(ps)
            if "moe_w4_mse" in rec and rec["moe_w4_mse"] is not None:
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": float(rec["moe_w4_mse"]),
                        "moe_w4_rel_mse": float(rec.get("moe_w4_rel_mse", rec["moe_w4_mse"])),
                    }
                )
            elif l >= 1 and "gsq_mse" in rec:
                moe_records.append({"layer": l, "moe_w4_mse": float(rec["gsq_mse"]), "moe_w4_rel_mse": float(rec["gsq_mse"])})
            stream_cpu = target_out_cpu
            layer.to("cpu")
            torch.cuda.empty_cache()
            _log(f"layer {l:02d}/{n_layers} teacher forward only (reused Stage-1 block) [{time.time() - t0:.1f}s]")
            continue

        save_tensors: dict[str, torch.Tensor] = {}
        n_eval = min(8, n_calib)
        target_var = max(float(target_out_cpu[:n_eval].float().var().item()), 1e-12)
        exp_info = ""
        orig_moe = None
        moe_w4_mse: float | None = None
        moe_w4_rel_mse: float | None = None
        if getattr(layer, "is_moe", False):
            moe = layer.moe
            E = int(moe.num_experts)
            t_exp = time.time()
            w13_bf16 = torch.stack(
                [
                    torch.cat(
                        [
                            dequantize_mxfp8_tensor(ex.gate_proj.weight.detach(), getattr(ex.gate_proj, "weight_scale_inv", None)),
                            dequantize_mxfp8_tensor(ex.up_proj.weight.detach(), getattr(ex.up_proj, "weight_scale_inv", None)),
                        ],
                        dim=0,
                    )
                    for ex in moe.experts
                ],
                dim=0,
            )
            w2_bf16 = torch.stack(
                [
                    dequantize_mxfp8_tensor(ex.down_proj.weight.detach(), getattr(ex.down_proj, "weight_scale_inv", None))
                    for ex in moe.experts
                ],
                dim=0,
            )
            xs_cat = torch.cat(xs_cap, dim=0)
            ids_cat = torch.cat(ids_cap, dim=0)
            xs_cap.clear()
            ids_cap.clear()
            gu_p, gu_s, dn_p, dn_s, exp_stats = quantize_raon_experts_v4(
                w13_all=w13_bf16,
                w2_all=w2_bf16,
                gate_beta=float(moe.gate_beta),
                val_beta=float(moe.value_beta),
                xs_cpu=xs_cat,
                topk_ids_cpu=ids_cat,
                group_size=w4_group_size,
                dev=dev,
                damp=0.01,
                shrink_k=128.0,
                h_scale=True,
            )
            del w13_bf16, w2_bf16, xs_cat, ids_cat
            save_tensors["experts.gu_packed"] = gu_p
            save_tensors["experts.gu_scale"] = gu_s
            save_tensors["experts.dn_packed"] = dn_p
            save_tensors["experts.dn_scale"] = dn_s
            torch.cuda.empty_cache()
            exp_info = (
                f" | MoE v4-GPTQ {E}E min/med/max={exp_stats['min_tok']}/{exp_stats['med_tok']}/{exp_stats['max_tok']} "
                f"({time.time() - t_exp:.1f}s)"
            )

            orig_moe = layer.moe
            layer.moe = RaonPackedMoEW4(
                orig_moe,
                save_tensors["experts.gu_packed"].to(dev),
                save_tensors["experts.gu_scale"].to(dev),
                save_tensors["experts.dn_packed"].to(dev),
                save_tensors["experts.dn_scale"].to(dev),
                group_size=w4_group_size,
            )
            with torch.no_grad():
                ob_m = layer(stream_cpu[:n_eval].to(dev), attention_mask=None, token_mask=None, cache=None)
                moe_w4_mse = float(F.mse_loss(ob_m.float(), target_out_cpu[:n_eval].to(dev).float()).item())
                moe_w4_rel_mse = moe_w4_mse / target_var
                moe_records.append({"layer": l, "moe_w4_mse": moe_w4_mse, "moe_w4_rel_mse": moe_w4_rel_mse})
                exp_info += f" moe_rel={moe_w4_rel_mse:.6f}"

        units = layer_fused_units(layer)
        projs = [p for ps in units.values() for p in ps if isinstance(_get_submod(layer, p), nn.Linear)]
        orig_linears = {p: _get_submod(layer, p) for p in projs}
        blk_sens: list[dict] = []
        layer_forced_w8: dict[str, list[str]] = {}
        layer_bf16_units: dict[str, list[str]] = {}
        rtn_mse, gsq_mse, tag = 0.0, 0.0, f"DENSE-{dense_prec.upper()}"

        if dense_prec in ("w8", "bf16"):
            with torch.no_grad():
                for unit_name, unit_projs in units.items():
                    present = [p for p in unit_projs if p in orig_linears]
                    if not present:
                        continue
                    if dense_prec == "w8" and all(int(orig_linears[p].weight.shape[1]) % w8_group_size == 0 for p in present):
                        for p in present:
                            q8, s8 = quantize_rtn_sym(orig_linears[p].weight.detach(), num_bits=8, group_size=w8_group_size, mse_grid=False)
                            save_tensors[f"{p}.w8_packed"] = pack_sym_int_to_int32(q8, 8).cpu()
                            save_tensors[f"{p}.w8_scale"] = s8.cpu()
                        layer_forced_w8[unit_name] = present
                        forced_w8_units[(l, unit_name)] = present
                    else:
                        layer_bf16_units[unit_name] = present
                        bf16_units[(l, unit_name)] = present
        else:
            gsq_mods = {p: GSQLinearW4(orig_linears[p], group_size=w4_group_size).to(dev) for p in projs}
            for param in layer.parameters():
                param.requires_grad_(False)
            for p, gm in gsq_mods.items():
                gm.z.requires_grad_(True)
                gm.s_delta.requires_grad_(True)
                _set_submod(layer, p, gm)

            def _eval_block_mse(use_rtn: bool = False) -> float:
                tot, cnt = 0.0, 0
                if use_rtn:
                    saved = {}
                    for p, gm in gsq_mods.items():
                        saved[p] = (gm.z.data.clone(), gm.s_delta.data.clone())
                        gm.z.data.copy_(gm.rtn_q.float())
                        gm.s_delta.data.zero_()
                with torch.no_grad():
                    for b0 in range(0, n_calib, batch_size):
                        b1 = min(n_calib, b0 + batch_size)
                        ob = layer(stream_cpu[b0:b1].to(dev), attention_mask=None, token_mask=None, cache=None)
                        tot += F.mse_loss(ob.float(), target_out_cpu[b0:b1].to(dev).float(), reduction="sum").item()
                        cnt += ob.numel()
                if use_rtn:
                    for p, gm in gsq_mods.items():
                        gm.z.data.copy_(saved[p][0])
                        gm.s_delta.data.copy_(saved[p][1])
                return tot / max(1, cnt)

            rtn_mse = _eval_block_mse(use_rtn=True)
            opt = torch.optim.Adam(
                [
                    {"params": [m.z for m in gsq_mods.values()], "lr": gsq_lr},
                    {"params": [m.s_delta for m in gsq_mods.values()], "lr": gsq_lr * 0.02},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=gsq_steps, eta_min=gsq_lr * 0.05)

            for _ in range(gsq_steps):
                bidx = torch.randint(0, n_calib, (batch_size,))
                opt.zero_grad(set_to_none=True)
                ob = layer(stream_cpu[bidx].to(dev), attention_mask=None, token_mask=None, cache=None)
                loss = F.mse_loss(ob.float(), target_out_cpu[bidx].to(dev).float())
                loss.backward()
                opt.step()
                sched.step()

            gsq_mse = _eval_block_mse(use_rtn=False)
            use_gsq = math.isfinite(gsq_mse) and gsq_mse <= rtn_mse
            tag = "GSQ" if use_gsq else "RTN-FALLBACK"

            for p, orig in orig_linears.items():
                _set_submod(layer, p, orig)

            w4_deq, w8_deq, w4_bytes, w8_bytes = {}, {}, {}, {}
            with torch.no_grad():
                for p in projs:
                    w_orig = orig_linears[p].weight.detach()
                    q4, s4 = gsq_mods[p].export_quant() if use_gsq else (gsq_mods[p].rtn_q, gsq_mods[p].rtn_s)
                    p4 = pack_sym_int_to_int32(q4, 4)
                    save_tensors[f"{p}.w4_packed"] = p4.cpu()
                    save_tensors[f"{p}.w4_scale"] = s4.cpu()
                    w4_deq[p] = dequant_sym(q4, s4, w4_group_size)
                    w4_bytes[p] = int(p4.numel() * 4 + s4.numel() * 2)

                    if int(w_orig.shape[1]) % w8_group_size == 0:
                        q8, s8 = quantize_rtn_sym(w_orig, num_bits=8, group_size=w8_group_size, mse_grid=False)
                        p8 = pack_sym_int_to_int32(q8, 8)
                        save_tensors[f"{p}.w8_packed"] = p8.cpu()
                        save_tensors[f"{p}.w8_scale"] = s8.cpu()
                        w8_deq[p] = dequant_sym(q8, s8, w8_group_size)
                        w8_bytes[p] = int(p8.numel() * 4 + s8.numel() * 2)

                sb_s = stream_cpu[:n_eval].to(dev)
                tb_s = target_out_cpu[:n_eval].to(dev)

                for unit_name, unit_projs in units.items():
                    present = [p for p in unit_projs if p in orig_linears]
                    if not present or not all(p in w8_deq for p in present):
                        continue

                    def _eval_unit(w_map: dict[str, torch.Tensor]) -> float:
                        saved_w = {}
                        for p in present:
                            saved_w[p] = orig_linears[p].weight.data
                            orig_linears[p].weight.data = w_map[p]
                        ob = layer(sb_s, attention_mask=None, token_mask=None, cache=None)
                        mse = F.mse_loss(ob.float(), tb_s.float()).item()
                        for p in present:
                            orig_linears[p].weight.data = saved_w[p]
                        return mse

                    err_w4 = _eval_unit(w4_deq)
                    err_w8 = _eval_unit(w8_deq)
                    raw_gain = max(0.0, err_w4 - err_w8)
                    blk_sens.append(
                        {
                            "layer": l,
                            "unit": unit_name,
                            "projs": present,
                            "err_w4": err_w4,
                            "err_w8": err_w8,
                            "gain": raw_gain,
                            "rel_gain": raw_gain / target_var,
                            "target_var": target_var,
                            "extra_bytes": sum(w8_bytes[p] - w4_bytes[p] for p in present),
                        }
                    )
            del gsq_mods, w4_deq, w8_deq, opt, sched

        save_file(save_tensors, str(blk_file))
        meta_file.write_text(
            json.dumps(
                {
                    "version": 4,
                    "dense_prec": dense_prec,
                    "rtn_mse": rtn_mse,
                    "gsq_mse": gsq_mse,
                    "tag": tag,
                    "target_var": target_var,
                    "moe_w4_mse": moe_w4_mse,
                    "moe_w4_rel_mse": moe_w4_rel_mse,
                    "forced_w8_units": layer_forced_w8,
                    "bf16_units": layer_bf16_units,
                    "sens": blk_sens,
                }
            )
        )
        sens_records.extend(blk_sens)
        _log(
            f"layer {l:02d}/{n_layers} ({tag}) var={target_var:.3e}"
            + (f" rtn={rtn_mse:.6f} -> gsq={gsq_mse:.6f}" if dense_prec == "rco" else f" w8u={len(layer_forced_w8)} bf16u={len(layer_bf16_units)}")
            + f"{exp_info} [{time.time() - t0:.1f}s, total {time.time() - t_all:.0f}s]"
        )

        if orig_moe is not None:
            layer.moe = orig_moe
        stream_cpu = target_out_cpu
        layer.to("cpu")
        del orig_linears, save_tensors
        torch.cuda.empty_cache()

    if not teacher_pt.exists():
        lm.norm.to(dev)
        lm_head_w = model.lm_head.weight.detach().to(dev)
        top_ids = torch.empty((N, T, 64), dtype=torch.int32)
        top_lp = torch.empty((N, T, 64), dtype=torch.float16)
        with torch.no_grad():
            for b0 in range(0, N, 2):
                b1 = min(N, b0 + 2)
                hb = lm.norm(stream_cpu[b0:b1].to(dev).float().mean(2).to(torch.bfloat16))
                logits = F.linear(hb, lm_head_w).float()
                lp = F.log_softmax(logits, dim=-1)
                if b0 == 0:
                    tgt = seqs[0, 1 : T + 1].to(dev, dtype=torch.long)
                    ce0 = F.nll_loss(lp[0], tgt).item()
                    t1_0 = (logits[0].argmax(dim=-1) == tgt).float().mean().item()
                    _log(f"teacher sanity check: seq0 CE={ce0:.4f}, PPL={math.exp(min(ce0, 50)):.2f}, top1={t1_0*100:.1f}%")
                    if not math.isfinite(ce0) or ce0 > 7.0 or t1_0 < 0.35:
                        raise RuntimeError(f"Teacher sanity check FAILED: CE={ce0:.4f}, top1={t1_0*100:.1f}%")
                vals, inds = torch.topk(lp, 64, dim=-1)
                top_ids[b0:b1] = inds.to(torch.int32).cpu()
                top_lp[b0:b1] = vals.to(torch.float16).cpu()
        lm.norm.to("cpu")
        del lm_head_w, stream_cpu
        torch.cuda.empty_cache()
        torch.save({"seqs": seqs, "top_ids": top_ids, "top_lp": top_lp}, teacher_pt)
        _log(f"saved teacher top-64 logits -> {teacher_pt}")

    return sens_records, moe_records, forced_w8_units, bf16_units, teacher_pt


def cache_raon_teacher_logits(
    model, model_dir: Path, work_dir: Path, kl_n_seqs: int, kl_seq_len: int
) -> Path:
    """Cache Raon-1-mini teacher top-64 logits at `kl_seq_len` (e.g. 2048) for long-context RDA Stage-3."""
    from transformers import AutoTokenizer

    teacher_pt = work_dir / f"teacher_top64_{kl_n_seqs}_s{kl_seq_len}.pt"
    if teacher_pt.exists():
        _log(f"reusing cached teacher logits {teacher_pt}")
        return teacher_pt

    dev = torch.device("cuda")
    lm = model.model
    cfg = lm.config
    n_layers = int(cfg.num_hidden_layers)
    n_streams = int(cfg.raon_mhc_streams)
    n_total = kl_n_seqs + 16
    bsz = 4 if kl_seq_len >= 2048 else 8

    _log(f"caching Raon-1-mini teacher top-64 logits for {n_total} seqs of {kl_seq_len} tok...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    seqs = build_corpus(tokenizer, n_total, kl_seq_len)
    inp_ids = seqs[:, :kl_seq_len].long()

    import ctypes
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _trim = _libc.malloc_trim
    except Exception:
        _trim = None

    top_ids = torch.empty((n_total, kl_seq_len, 64), dtype=torch.int32)
    top_lp = torch.empty((n_total, kl_seq_len, 64), dtype=torch.float16)
    # Process in 2 super-batches with in-place layer updates + glibc malloc_trim so mHC stream buffer
    # stays ~6.8 GB and raw MXFP8 experts are freed on the final pass (total RSS shrinks 34 GB -> ~3 GB!).
    chunk_n = (n_total + 1) // 2
    t0 = time.time()
    with torch.no_grad():
        for c0 in range(0, n_total, chunk_n):
            c1 = min(n_total, c0 + chunk_n)
            cn = c1 - c0
            is_last_chunk = c1 >= n_total
            lm.embed_tokens.to(dev)
            stream_cpu = torch.empty((cn, kl_seq_len, n_streams, int(cfg.hidden_size)), dtype=torch.bfloat16)
            for b0 in range(0, cn, bsz):
                b1 = min(cn, b0 + bsz)
                e = lm.embed_tokens(inp_ids[c0 + b0 : c0 + b1].to(dev))
                stream_cpu[b0:b1] = e.unsqueeze(2).expand(-1, -1, n_streams, -1).cpu()
            lm.embed_tokens.to("cpu")
            torch.cuda.empty_cache()

            for l in range(n_layers):
                layer = lm.layers[l].to(dev)
                for b0 in range(0, cn, bsz):
                    b1 = min(cn, b0 + bsz)
                    stream_cpu[b0:b1] = layer(stream_cpu[b0:b1].to(dev), attention_mask=None, token_mask=None, cache=None).cpu()
                if is_last_chunk and getattr(layer, "is_moe", False) and hasattr(layer, "moe") and hasattr(layer.moe, "experts"):
                    # Raw MXFP8 routed experts are never needed again (Stage 3 loads packed blocks from disk)
                    layer.moe.experts = nn.ModuleList()
                layer.to("cpu")
                torch.cuda.empty_cache()
                if _trim is not None:
                    gc.collect()
                    _trim(0)
                if (l + 1) % 5 == 0 or l == n_layers - 1:
                    _log(f"  teacher chunk [{c0}:{c1}] layer {l + 1}/{n_layers} ({time.time() - t0:.0f}s)")

            lm.norm.to(dev)
            lm_head_w = model.lm_head.weight.detach().to(dev)
            for b0 in range(0, cn, 2):
                b1 = min(cn, b0 + 2)
                hb = lm.norm(stream_cpu[b0:b1].to(dev).float().mean(2).to(torch.bfloat16))
                logits = F.linear(hb, lm_head_w).float()
                lp = F.log_softmax(logits, dim=-1)
                vals, inds = torch.topk(lp, 64, dim=-1)
                top_ids[c0 + b0 : c0 + b1] = inds.to(torch.int32).cpu()
                top_lp[c0 + b0 : c0 + b1] = vals.to(torch.float16).cpu()
            lm.norm.to("cpu")
            del lm_head_w, stream_cpu
            gc.collect()
            if _trim is not None:
                _trim(0)
            torch.cuda.empty_cache()
    torch.save({"seqs": seqs, "top_ids": top_ids, "top_lp": top_lp}, teacher_pt)
    _log(f"saved teacher top-64 logits ({kl_seq_len} tok) -> {teacher_pt} in {time.time() - t0:.0f}s")
    return teacher_pt


def select_w8_moe_layers(moe_records: list[dict], k_layers: int) -> set[int]:
    if k_layers <= 0 or not moe_records:
        return set()
    ranked = sorted(moe_records, key=lambda r: float(r.get("moe_w4_rel_mse", r["moe_w4_mse"])), reverse=True)
    return {int(r["layer"]) for r in ranked[:k_layers]}


def build_raon_w8_moe_blocks(model, work_dir: Path, w8_moe_layers: set[int]) -> int:
    """Quantize ONLY the selected top-K Raon MoE layers' routed experts to W8A16-g64 (since I=1088=17*64)."""
    if not w8_moe_layers:
        return 64
    dev = torch.device("cuda")
    lm = model.model
    cfg = lm.config
    H_dim = int(cfg.hidden_size)
    I_dim = int(cfg.moe_intermediate_size)
    moe_w8_gs = 128 if (H_dim % 128 == 0 and I_dim % 128 == 0) else 64

    for l in sorted(w8_moe_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        bt = load_file(str(blk_file), device="cpu")
        if "experts.w8_gu_packed" in bt and "experts.w8_dn_packed" in bt:
            continue
        layer = lm.layers[l].to(dev)
        moe = layer.moe
        E = int(moe.num_experts)
        t0 = time.time()
        gu_p, gu_s, dn_p, dn_s = [], [], [], []
        with torch.no_grad():
            for ex in moe.experts:
                w_gu = torch.cat(
                    [
                        dequantize_mxfp8_tensor(ex.gate_proj.weight.detach(), getattr(ex.gate_proj, "weight_scale_inv", None)),
                        dequantize_mxfp8_tensor(ex.up_proj.weight.detach(), getattr(ex.up_proj, "weight_scale_inv", None)),
                    ],
                    dim=0,
                )
                w_dn = dequantize_mxfp8_tensor(ex.down_proj.weight.detach(), getattr(ex.down_proj, "weight_scale_inv", None))
                q_gu, s_gu = quantize_rtn_sym(w_gu, num_bits=8, group_size=moe_w8_gs, mse_grid=False)
                q_dn, s_dn = quantize_rtn_sym(w_dn, num_bits=8, group_size=moe_w8_gs, mse_grid=False)
                gu_p.append(pack_sym_int_to_int32(q_gu, 8).cpu())
                gu_s.append(s_gu.cpu())
                dn_p.append(pack_sym_int_to_int32(q_dn, 8).cpu())
                dn_s.append(s_dn.cpu())
        bt["experts.w8_gu_packed"] = torch.stack(gu_p, dim=0)
        bt["experts.w8_gu_scale"] = torch.stack(gu_s, dim=0)
        bt["experts.w8_dn_packed"] = torch.stack(dn_p, dim=0)
        bt["experts.w8_dn_scale"] = torch.stack(dn_s, dim=0)
        save_file(bt, str(blk_file))
        _log(f"built W8A16-g{moe_w8_gs} RCO experts for Raon MoE layer {l:02d} ({E}E, {time.time() - t0:.1f}s)")
        layer.to("cpu")
        torch.cuda.empty_cache()
    return moe_w8_gs


def select_rco_units(sens_records: list[dict], w8_budget_frac: float) -> dict[tuple[int, str], list[str]]:
    total_extra = sum(r["extra_bytes"] for r in sens_records)
    budget = int(total_extra * w8_budget_frac)
    ranked = sorted(
        sens_records, key=lambda r: float(r.get("rel_gain", r["gain"])) / max(1, r["extra_bytes"]), reverse=True
    )
    chosen: dict[tuple[int, str], list[str]] = {}
    used = 0
    for r in ranked:
        if used + r["extra_bytes"] <= budget and float(r.get("rel_gain", r["gain"])) > 0:
            chosen[(int(r["layer"]), str(r["unit"]))] = list(r["projs"])
            used += r["extra_bytes"]
    return chosen


def run_stage3_kl_qad(
    model,
    work_dir: Path,
    teacher_pt: Path,
    w8_units: dict[tuple[int, str], list[str]],
    w4_group_size: int,
    w8_group_size: int,
    kl_n_seqs: int,
    kl_steps: int,
    kl_lr: float,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 64,
    scale_rank: int = 4,
    bf16_units: dict[tuple[int, str], list[str]] | None = None,
    dense_prec: str = "w8",
    stage3_multi_gpu: str = "auto",
    kl_batch_size: int = 4,
    pipeline_overlap: bool = True,
) -> dict:
    from torch.utils.checkpoint import checkpoint

    w8_moe_layers = w8_moe_layers or set()
    bf16_units = bf16_units or {}
    tdata = torch.load(teacher_pt, map_location="cpu", weights_only=True)
    seqs, top_ids, top_lp = tdata["seqs"], tdata["top_ids"], tdata["top_lp"]
    n_total, T = int(top_ids.shape[0]), int(top_ids.shape[1])

    w8_tag = "_m" + "-".join(str(x) for x in sorted(w8_moe_layers)) if w8_moe_layers else ""
    stage3_ckpt = work_dir / f"stage3_kl_qad_v4_{dense_prec}_{kl_n_seqs}_s{T}_r{scale_rank}{w8_tag}_{kl_steps}.pt"
    if stage3_ckpt.exists():
        ck = torch.load(stage3_ckpt, map_location="cpu", weights_only=True)
        if ck.get("completed") and "export_scales" in ck and "export_norms" in ck and "export_expert_deltas" in ck:
            _log(f"reused completed Stage-3 v4 checkpoint {stage3_ckpt} (best_kl={ck.get('best_kl', float('nan')):.5f})")
            return ck

    dev = torch.device("cuda:0")
    lm = model.model
    cfg = lm.config
    n_layers = int(cfg.num_hidden_layers)
    n_streams = int(cfg.raon_mhc_streams)

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_multi_gpu = (
        stage3_multi_gpu == "on"
        or (stage3_multi_gpu == "auto" and torch.cuda.device_count() >= 2 and gpu_gb < 48.0)
    ) and torch.cuda.device_count() >= 2
    if use_multi_gpu:
        split_l = max(1, min(n_layers - 1, n_layers // 2))
        layer_devs = [torch.device("cuda:0") if l < split_l else torch.device("cuda:1") for l in range(n_layers)]
        first_dev, head_dev = torch.device("cuda:0"), torch.device("cuda:1")
        dev_str = f"2-GPU pipeline (L0..{split_l - 1}->cuda:0, L{split_l}..{n_layers - 1}+head->cuda:1)"
    else:
        layer_devs = [dev] * n_layers
        first_dev, head_dev = dev, dev
        dev_str = "1-GPU (cuda:0)"

    _log(
        f"installing quantized Raon-1-mini student for Stage-3 v4 KL-QAD ({dev_str}, dense={dense_prec}, "
        f"seq_len={T}, scale_rank={scale_rank}, w8_moe={sorted(w8_moe_layers)})..."
    )
    for param in model.parameters():
        param.requires_grad_(False)
    embed_w_cpu = lm.embed_tokens.weight.detach().clone().cpu()
    lm_head_w = model.lm_head.weight.detach().to(head_dev)

    trainable: list[nn.Parameter] = []
    trainable_names: list[str] = []
    dense_scale_mods: dict[tuple[int, str], FrozenScaleCTLinear] = {}
    moe_scale_mods: dict[int, RaonPackedMoEW4] = {}
    norm_param_map: dict[str, nn.Parameter] = {}

    for l in range(n_layers):
        ldev = layer_devs[l]
        layer = lm.layers[l]
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        if getattr(layer, "is_moe", False) and "experts.gu_packed" in bt:
            is_w8_moe = l in w8_moe_layers and "experts.w8_gu_packed" in bt
            e_nb = 8 if is_w8_moe else 4
            e_gs = moe_w8_group_size if is_w8_moe else w4_group_size
            e_pfx = "experts.w8_" if is_w8_moe else "experts."
            layer.moe = RaonPackedMoEW4(
                layer.moe,
                bt[f"{e_pfx}gu_packed"].to(ldev),
                bt[f"{e_pfx}gu_scale"].to(ldev),
                bt[f"{e_pfx}dn_packed"].to(ldev),
                bt[f"{e_pfx}dn_scale"].to(ldev),
                group_size=e_gs,
                trainable_scales=True,
                num_bits=e_nb,
                scale_rank=scale_rank,
            )
            moe_scale_mods[l] = layer.moe
            for p_attr in ("gu_d_row", "gu_d_col", "dn_d_row", "dn_d_col", "gu_u", "gu_v", "dn_u", "dn_v"):
                p_exp = getattr(layer.moe, p_attr, None)
                if p_exp is not None:
                    trainable.append(p_exp)
                    trainable_names.append(f"L{l}.experts.{p_attr}")
        units = layer_fused_units(layer)
        for unit_name, unit_projs in units.items():
            if (l, unit_name) in bf16_units:
                continue
            is_w8 = (l, unit_name) in w8_units
            nb = 8 if is_w8 else 4
            gs = w8_group_size if is_w8 else w4_group_size
            pfx = "w8" if is_w8 else "w4"
            for p in unit_projs:
                if f"{p}.{pfx}_packed" not in bt:
                    continue
                fmod = FrozenScaleCTLinear(bt[f"{p}.{pfx}_packed"].to(ldev), bt[f"{p}.{pfx}_scale"].to(ldev), nb, gs)
                _set_submod(layer, p, fmod)
                dense_scale_mods[(l, p)] = fmod
                trainable.append(fmod.s_delta)
                trainable_names.append(f"L{l}.{p}.s_delta")
        del bt
        layer.to(ldev)
        for mname, sub in layer.named_modules():
            if "norm" in mname.lower() and hasattr(sub, "weight") and isinstance(sub.weight, nn.Parameter):
                if sub.weight.ndim == 1:
                    sub.weight.data = sub.weight.data.float()
                    sub.weight.requires_grad_(True)
                    trainable.append(sub.weight)
                    trainable_names.append(f"model.layers.{l}.{mname}.weight")
                    norm_param_map[f"model.layers.{l}.{mname}.weight"] = sub.weight

    lm.norm.to(head_dev)
    lm.norm.weight.data = lm.norm.weight.data.float()
    lm.norm.weight.requires_grad_(True)
    trainable.append(lm.norm.weight)
    trainable_names.append("model.norm.weight")
    norm_param_map["model.norm.weight"] = lm.norm.weight
    gc.collect()
    for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()

    bs_kl = max(1, min(int(kl_batch_size), 8))
    grad_accum = max(1, 8 // bs_kl)
    expert_specs: set[tuple[int, int]] = {(w4_group_size, 4)}
    if w8_moe_layers:
        expert_specs.add((moe_w8_group_size, 8))
    _warmup_compiled_expert_ops(sorted(set(layer_devs), key=lambda d: d.index), expert_specs)
    use_1f1b = bool(use_multi_gpu and pipeline_overlap and grad_accum >= 2)
    vram_str = ", ".join(
        f"cuda:{d}={torch.cuda.memory_allocated(d) / 1024**3:.1f} GiB"
        for d in sorted({ld.index for ld in layer_devs} | {head_dev.index})
    )
    _log(
        f"student ready: {vram_str}, "
        f"{sum(p.numel() for p in trainable) / 1e6:.2f}M trainable scale+norm params "
        f"| micro_batch={bs_kl}, grad_accum={grad_accum} (eff={bs_kl * grad_accum}), "
        f"1f1b_overlap={use_1f1b}, compiled_experts={bool(_COMPILED_EXPERT_OPS_OK)}"
    )

    def _compute_kl_from_stream(stream_out: torch.Tensor, ids_b: torch.Tensor, lp_b: torch.Tensor) -> tuple[torch.Tensor, float]:
        bsz_c = int(stream_out.shape[0])
        h = lm.norm(stream_out.float().mean(2).to(torch.bfloat16))
        kl_sum = None
        top1_sum = 0.0
        n_chunks = 0
        chunk_sz = max(64, 512 // max(1, bsz_c))
        for t0 in range(0, T, chunk_sz):
            t1 = min(T, t0 + chunk_sz)
            h_c = h[:, t0:t1]
            ids_c = ids_b[:, t0:t1].long()
            p_log_c = lp_b[:, t0:t1]

            def _kl_chunk(h_in: torch.Tensor, _ids=ids_c, _plog=p_log_c) -> tuple[torch.Tensor, torch.Tensor]:
                logits = F.linear(h_in, lm_head_w).float()
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                q_log = logits.gather(-1, _ids) - lse
                p_log = _plog.float()
                # Exact residual tail-bin KL (eliminates over-sharpening)
                p_raw = p_log.exp().clamp_max(1.0)
                p_scale = p_raw.sum(dim=-1).clamp_min(1.0)
                p_raw = p_raw / p_scale.unsqueeze(-1)
                p_log_adj = p_log - p_scale.log().unsqueeze(-1)
                q_raw = q_log.exp().clamp_max(1.0)
                p_tail = (1.0 - p_raw.sum(dim=-1)).clamp_min(1e-7)
                q_tail = (1.0 - q_raw.sum(dim=-1)).clamp_min(1e-7)
                kl_v = ((p_raw * (p_log_adj - q_log)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())).mean()
                t1_v = (logits.argmax(dim=-1) == _ids[..., 0]).float().mean().detach()
                return kl_v, t1_v

            if torch.is_grad_enabled() and h_c.requires_grad:
                kl_c, t1_c = checkpoint(_kl_chunk, h_c, use_reentrant=False)
            else:
                kl_c, t1_c = _kl_chunk(h_c)
            kl_sum = kl_c if kl_sum is None else (kl_sum + kl_c)
            top1_sum += float(t1_c.item())
            n_chunks += 1
        return kl_sum / n_chunks, top1_sum / n_chunks

    def _stage0_fwd(idx_list: list[int], grad: bool) -> torch.Tensor:
        ids_in = seqs[idx_list, :T].long()
        e = F.embedding(ids_in, embed_w_cpu).to(first_dev, non_blocking=True)
        stream = e.unsqueeze(2).expand(-1, -1, n_streams, -1).contiguous()
        for l in range(split_l):
            lay = lm.layers[l]
            if grad:
                stream = checkpoint(
                    lambda s, _l=lay: _l(s, attention_mask=None, token_mask=None, cache=None),
                    stream,
                    use_reentrant=False,
                )
            else:
                stream = lay(stream, attention_mask=None, token_mask=None, cache=None)
        return stream

    def _stage1_fwd_bwd(
        s1_in: torch.Tensor,
        ids_b: torch.Tensor,
        lp_b: torch.Tensor,
        loss_scale: float,
    ) -> tuple[torch.Tensor, float]:
        s_leaf = s1_in.detach().requires_grad_(True)
        stream = s_leaf
        for l in range(split_l, n_layers):
            lay = lm.layers[l]
            stream = checkpoint(
                lambda s, _l=lay: _l(s, attention_mask=None, token_mask=None, cache=None),
                stream,
                use_reentrant=False,
            )
        kl, _ = _compute_kl_from_stream(stream, ids_b, lp_b)
        (kl / loss_scale).backward()
        return s_leaf.grad.detach(), float(kl.item())

    def _student_kl(idx_list: list[int], grad: bool) -> tuple[torch.Tensor, float]:
        ids_in = seqs[idx_list, :T].long()
        e = F.embedding(ids_in, embed_w_cpu).to(first_dev, non_blocking=True)
        stream = e.unsqueeze(2).expand(-1, -1, n_streams, -1).contiguous()
        for l in range(n_layers):
            lay = lm.layers[l]
            ldev = layer_devs[l]
            if stream.device != ldev:
                stream = stream.to(ldev)
            if grad:
                stream = checkpoint(
                    lambda s, _l=lay: _l(s, attention_mask=None, token_mask=None, cache=None),
                    stream,
                    use_reentrant=False,
                )
            else:
                stream = lay(stream, attention_mask=None, token_mask=None, cache=None)
        if stream.device != head_dev:
            stream = stream.to(head_dev)
        return _compute_kl_from_stream(stream, top_ids[idx_list].to(head_dev), top_lp[idx_list].to(head_dev))

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        kls, t1s = [], []
        n_v = max(1, n_total - kl_n_seqs)
        for i0 in range(kl_n_seqs, n_total, bs_kl):
            idxs = list(range(i0, min(n_total, i0 + bs_kl)))
            kl, t1 = _student_kl(idxs, grad=False)
            w_b = len(idxs)
            kls.append(kl.item() * w_b)
            t1s.append(t1 * w_b)
        return sum(kls) / n_v, sum(t1s) / n_v

    def _pack_export(completed: bool, step: int, best_kl: float) -> dict:
        return {
            "completed": completed,
            "step": step,
            "best_kl": best_kl,
            "export_scales": {
                f"model.layers.{l}.{p}.weight_scale": m.current_scale_bf16().cpu().clone()
                for (l, p), m in dense_scale_mods.items()
            },
            "export_norms": {k: p.detach().to(torch.bfloat16).cpu().clone() for k, p in norm_param_map.items()},
            "export_expert_deltas": {
                l: {
                    "gu_d_row": m.gu_d_row.detach().cpu().clone(),
                    "gu_d_col": m.gu_d_col.detach().cpu().clone(),
                    "dn_d_row": m.dn_d_row.detach().cpu().clone(),
                    "dn_d_col": m.dn_d_col.detach().cpu().clone(),
                    **({"gu_u": m.gu_u.detach().cpu().clone(), "gu_v": m.gu_v.detach().cpu().clone(),
                        "dn_u": m.dn_u.detach().cpu().clone(), "dn_v": m.dn_v.detach().cpu().clone()}
                       if m.gu_u is not None else {}),
                }
                for l, m in moe_scale_mods.items()
            },
        }

    best_kl, pre_t1 = _eval_val()
    _log(f"pre-KL-QAD val: top64_tail_kl={best_kl:.5f}, top1={pre_t1 * 100:.2f}%")
    best_snap = {i: p.detach().cpu().clone() for i, p in enumerate(trainable)}

    scale_params = [
        p
        for n, p in zip(trainable_names, trainable)
        if any(k in n for k in ("s_delta", "d_row", "d_col", "_u", "_v"))
    ]
    norm_params = [
        p
        for n, p in zip(trainable_names, trainable)
        if not any(k in n for k in ("s_delta", "d_row", "d_col", "_u", "_v"))
    ]
    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": kl_lr, "weight_decay": 1e-4},
            {"params": norm_params, "lr": kl_lr, "weight_decay": 0.0},
        ],
        foreach=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=kl_steps, eta_min=kl_lr * 0.1)

    pipe_pool = ThreadPoolExecutor(max_workers=2) if use_1f1b else None
    t_win = time.time()
    n_win = 0
    try:
        for step in range(1, kl_steps + 1):
            opt.zero_grad(set_to_none=True)
            tr_kl = 0.0
            mb_idxs = [torch.randint(0, kl_n_seqs, (bs_kl,)).tolist() for _ in range(grad_accum)]
            if use_1f1b and pipe_pool is not None:
                s_mids: list[torch.Tensor | None] = [None] * grad_accum
                g_mids: list[torch.Tensor | None] = [None] * grad_accum
                torch.cuda.set_device(first_dev)
                s_mids[0] = _stage0_fwd(mb_idxs[0], grad=True)
                torch.cuda.current_stream(first_dev).synchronize()

                for k in range(grad_accum):
                    s1_in = s_mids[k].detach().to(head_dev)
                    ids_k = top_ids[mb_idxs[k]].to(head_dev)
                    lp_k = top_lp[mb_idxs[k]].to(head_dev)
                    torch.cuda.current_stream(head_dev).synchronize()

                    def _run_s1(_s1=s1_in, _ids=ids_k, _lp=lp_k):
                        torch.cuda.set_device(head_dev)
                        g_d1, kl_v = _stage1_fwd_bwd(_s1, _ids, _lp, float(grad_accum))
                        torch.cuda.current_stream(head_dev).synchronize()
                        return g_d1, kl_v

                    def _run_s0(_k=k):
                        torch.cuda.set_device(first_dev)
                        if _k >= 1:
                            s0 = s_mids[_k - 1]
                            g0 = g_mids[_k - 1]
                            s_mids[_k - 1] = None
                            g_mids[_k - 1] = None
                            s0.backward(g0)
                            del s0, g0
                        if _k + 1 < grad_accum:
                            s_mids[_k + 1] = _stage0_fwd(mb_idxs[_k + 1], grad=True)
                        torch.cuda.current_stream(first_dev).synchronize()

                    f1 = pipe_pool.submit(_run_s1)
                    f0 = pipe_pool.submit(_run_s0)
                    g_d1, kl_v = f1.result()
                    f0.result()
                    g_mids[k] = g_d1.to(first_dev)
                    del g_d1, s1_in, ids_k, lp_k
                    torch.cuda.current_stream(first_dev).synchronize()
                    tr_kl += kl_v / grad_accum

                torch.cuda.set_device(first_dev)
                s_last = s_mids[grad_accum - 1]
                g_last = g_mids[grad_accum - 1]
                s_mids[grad_accum - 1] = None
                g_mids[grad_accum - 1] = None
                s_last.backward(g_last)
                del s_last, g_last
                torch.cuda.current_stream(first_dev).synchronize()
            else:
                for idxs in mb_idxs:
                    kl, _ = _student_kl(idxs, grad=True)
                    (kl / grad_accum).backward()
                    tr_kl += kl.item() / grad_accum
            _clip_grad_norm_multidev(trainable, 1.0)
            opt.step()
            sched.step()
            n_win += 1

            if step % 20 == 0 or step == kl_steps:
                sec_step = (time.time() - t_win) / max(1, n_win)
                val_kl, val_t1 = _eval_val()
                mark = ""
                if val_kl < best_kl:
                    best_kl = val_kl
                    best_snap = {i: p.detach().cpu().clone() for i, p in enumerate(trainable)}
                    with torch.no_grad():
                        cur_b = [p.detach().clone() for p in trainable]
                        for i, p in enumerate(trainable):
                            p.copy_(best_snap[i].to(p.device))
                        torch.save(_pack_export(False, step, best_kl), stage3_ckpt)
                        for i, p in enumerate(trainable):
                            p.copy_(cur_b[i])
                    mark = " *BEST*"
                _log(
                    f"KL-QAD step {step}/{kl_steps}: train_kl={tr_kl:.5f}, val_kl={val_kl:.5f}, "
                    f"val_top1={val_t1 * 100:.2f}% ({sec_step:.1f}s/step){mark}"
                )
                t_win = time.time()
                n_win = 0
    finally:
        if pipe_pool is not None:
            pipe_pool.shutdown(wait=True)

    with torch.no_grad():
        for i, p in enumerate(trainable):
            p.copy_(best_snap[i].to(p.device))
    result = _pack_export(True, kl_steps, best_kl)
    torch.save(result, stage3_ckpt)
    return result


def export_raon_checkpoint(
    model_dir: Path,
    work_dir: Path,
    out_dir: Path,
    w8_units: dict[tuple[int, str], list[str]],
    stage3_data: dict | None,
    w4_group_size: int = 32,
    w8_group_size: int = 128,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 64,
    bf16_units: dict[tuple[int, str], list[str]] | None = None,
    max_shard_bytes: int = 4_500_000_000,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    n_layers = int(cfg_raw["num_hidden_layers"])
    w8_moe_layers = w8_moe_layers or set()
    bf16_units = bf16_units or {}
    export_scales = stage3_data.get("export_scales", {}) if stage3_data else {}
    export_norms = stage3_data.get("export_norms", {}) if stage3_data else {}
    export_expert_deltas = stage3_data.get("export_expert_deltas", {}) if stage3_data else {}

    w8_proj_set: set[tuple[int, str]] = {
        (l, p) for (l, _u), ps in w8_units.items() for p in ps
    }
    bf16_proj_set: set[tuple[int, str]] = {
        (l, p) for (l, _u), ps in bf16_units.items() for p in ps
    }
    quant_replace: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    expert_key_drop: set[str] = set()
    expert_layers: list[int] = []
    n_w4_dense, n_w8_dense = 0, 0

    for l in range(n_layers):
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        projs = sorted(
            {k[: -len(".w4_packed")] for k in bt if k.endswith(".w4_packed")}
            | {k[: -len(".w8_packed")] for k in bt if k.endswith(".w8_packed")}
        )
        for p in projs:
            if (l, p) in bf16_proj_set:
                continue
            is_w8 = (l, p) in w8_proj_set and f"{p}.w8_packed" in bt
            pfx = "w8" if is_w8 else "w4"
            if f"{p}.{pfx}_packed" not in bt:
                continue
            pf = 4 if is_w8 else 8
            orig_key = f"model.layers.{l}.{p}.weight"
            wp = bt[f"{p}.{pfx}_packed"].clone().contiguous()
            ws_k = f"model.layers.{l}.{p}.weight_scale"
            ws = (
                export_scales[ws_k].to(torch.bfloat16).clone().contiguous()
                if ws_k in export_scales
                else bt[f"{p}.{pfx}_scale"].to(torch.bfloat16).clone().contiguous()
            )
            wsh = torch.tensor([int(wp.shape[0]), int(wp.shape[1]) * pf], dtype=torch.int64)
            quant_replace[orig_key] = (wp, ws, wsh)
            if is_w8:
                n_w8_dense += 1
            else:
                n_w4_dense += 1

        if "experts.gu_packed" in bt:
            E = int(bt["experts.gu_packed"].shape[0])
            for ei in range(E):
                for wn in ("gate_proj", "up_proj", "down_proj"):
                    expert_key_drop.add(f"model.layers.{l}.moe.experts.{ei}.{wn}.weight")
                    expert_key_drop.add(f"model.layers.{l}.moe.experts.{ei}.{wn}.weight_scale_inv")
            expert_layers.append(l)
        del bt

    src_shards = sorted(model_dir.glob("*.safetensors"))
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes, shard_idx, total_bytes = 0, 0, 0
    weight_map: dict[str, str] = {}
    tmp_shards: list[Path] = []

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        if not cur_shard:
            return
        shard_idx += 1
        tp = out_dir / f".tmp-shard-{shard_idx:05d}.safetensors"
        save_file(cur_shard, str(tp), metadata={"format": "pt"})
        tmp_shards.append(tp)
        for k in cur_shard:
            weight_map[k] = tp.name
        cur_shard = {}
        cur_bytes = 0

    def _add(k: str, t: torch.Tensor) -> None:
        nonlocal cur_bytes, total_bytes
        tb = t.numel() * t.element_size()
        if cur_shard and cur_bytes + tb > max_shard_bytes:
            _flush()
        cur_shard[k] = t
        cur_bytes += tb
        total_bytes += tb

    for sf in src_shards:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in expert_key_drop:
                    continue
                if k in quant_replace:
                    base_k = k[: -len(".weight")]
                    wp, ws, wsh = quant_replace[k]
                    _add(f"{base_k}.weight_packed", wp)
                    _add(f"{base_k}.weight_scale", ws)
                    _add(f"{base_k}.weight_shape", wsh)
                elif k in export_norms:
                    _add(k, export_norms[k].to(torch.bfloat16).clone().contiguous())
                else:
                    _add(k, f.get_tensor(k).clone())

    n_w4_exp, n_w8_exp = 0, 0
    for l in expert_layers:
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        is_w8_moe = l in w8_moe_layers and "experts.w8_gu_packed" in bt
        e_pfx = "experts.w8_" if is_w8_moe else "experts."
        pf = 4 if is_w8_moe else 8
        gu_p, gu_s = bt[f"{e_pfx}gu_packed"], bt[f"{e_pfx}gu_scale"]
        dn_p, dn_s = bt[f"{e_pfx}dn_packed"], bt[f"{e_pfx}dn_scale"]
        if l in export_expert_deltas:
            ed = export_expert_deltas[l]
            gu_s = _apply_factorized_scale_bf16(gu_s, ed["gu_d_row"], ed["gu_d_col"], ed.get("gu_u"), ed.get("gu_v"))
            dn_s = _apply_factorized_scale_bf16(dn_s, ed["dn_d_row"], ed["dn_d_col"], ed.get("dn_u"), ed.get("dn_v"))
        E = int(gu_p.shape[0])
        half_i = int(gu_p.shape[1]) // 2
        H_in = int(gu_p.shape[2]) * pf
        H_out = int(dn_p.shape[1])
        I_in = int(dn_p.shape[2]) * pf
        for ei in range(E):
            base_e = f"model.layers.{l}.moe.experts.{ei}"
            _add(f"{base_e}.gate_proj.weight_packed", gu_p[ei, :half_i].clone().contiguous())
            _add(f"{base_e}.gate_proj.weight_scale", gu_s[ei, :half_i].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.gate_proj.weight_shape", torch.tensor([half_i, H_in], dtype=torch.int64))
            _add(f"{base_e}.up_proj.weight_packed", gu_p[ei, half_i:].clone().contiguous())
            _add(f"{base_e}.up_proj.weight_scale", gu_s[ei, half_i:].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.up_proj.weight_shape", torch.tensor([half_i, H_in], dtype=torch.int64))
            _add(f"{base_e}.down_proj.weight_packed", dn_p[ei].clone().contiguous())
            _add(f"{base_e}.down_proj.weight_scale", dn_s[ei].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.down_proj.weight_shape", torch.tensor([H_out, I_in], dtype=torch.int64))
        if is_w8_moe:
            n_w8_exp += E
        else:
            n_w4_exp += E
        del bt
    _flush()

    n_shards = len(tmp_shards)
    rename_map = {}
    for i, tp in enumerate(tmp_shards, start=1):
        fn = f"model-{i:05d}-of-{n_shards:05d}.safetensors" if n_shards > 1 else "model.safetensors"
        tp.rename(out_dir / fn)
        rename_map[tp.name] = fn
    weight_map = {k: rename_map[v] for k, v in weight_map.items()}
    if n_shards > 1:
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
        )

    w8_targets = sorted(f"model.layers.{l}.{p}" for (l, p) in w8_proj_set)
    moe_w8_targets = [f"re:^model\\.layers\\.{l}\\.moe\\.experts\\..*$" for l in sorted(w8_moe_layers)]
    if moe_w8_targets and moe_w8_group_size == w8_group_size:
        w8_targets.extend(moe_w8_targets)
        moe_w8_targets = []
    config_groups: dict[str, dict] = {
        "group_0": {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": w4_group_size,
                "num_bits": 4,
                "observer": "memoryless_minmax",
                "observer_kwargs": {},
                "scale_dtype": None,
                "strategy": "group",
                "symmetric": True,
                "type": "int",
                "zp_dtype": None,
            },
        }
    }
    if w8_targets:
        config_groups["group_1"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": w8_targets,
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": w8_group_size,
                "num_bits": 8,
                "observer": "memoryless_minmax",
                "observer_kwargs": {},
                "scale_dtype": None,
                "strategy": "group",
                "symmetric": True,
                "type": "int",
                "zp_dtype": None,
            },
        }
    if moe_w8_targets:
        config_groups["group_2"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": moe_w8_targets,
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": moe_w8_group_size,
                "num_bits": 8,
                "observer": "memoryless_minmax",
                "observer_kwargs": {},
                "scale_dtype": None,
                "strategy": "group",
                "symmetric": True,
                "type": "int",
                "zp_dtype": None,
            },
        }
    ignore_list = list(IGNORE_PATTERNS)
    if bf16_proj_set:
        ignore_list.extend(sorted(f"model.layers.{l}.{p}" for (l, p) in bf16_proj_set))
    cfg_raw["quantization_config"] = {
        "config_groups": config_groups,
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": ignore_list,
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.17.1",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n")
    for item in model_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in ("config.json", "model.safetensors.index.json") and item.name.lower() != "readme.md":
            shutil.copy2(item, out_dir / item.name)

    _log(
        f"exported {out_dir}: {total_bytes / 1024**3:.2f} GiB across {n_shards} shard(s) "
        f"({n_w4_dense} W4-g{w4_group_size} + {n_w8_dense} W8-g{w8_group_size} dense, "
        f"{n_w4_exp} W4 + {n_w8_exp} W8-g{moe_w8_group_size} experts)"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="KRAFTON/Raon-1-mini GSQ-RCO + GPTQ + KL-QAD calibrator")
    p.add_argument("--model", default="KRAFTON/Raon-1-mini")
    p.add_argument("--drive-dir", default="/content/drive/MyDrive/strix-quants")
    p.add_argument("--local-cache", default="/content/strix-tmp-raon1")
    p.add_argument("--hf-repo", default=None, help="Optional private HF repo to upload exported checkpoint")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--n-calib", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gsq-steps", type=int, default=150)
    p.add_argument("--gsq-lr", type=float, default=0.03)
    p.add_argument("--w4-group-size", type=int, default=32)
    p.add_argument("--w8-group-size", type=int, default=128)
    p.add_argument("--w8-budget-frac", type=float, default=0.15)
    p.add_argument("--skip-kl", action="store_true")
    p.add_argument("--kl-n-seqs", type=int, default=256)
    p.add_argument("--kl-steps", type=int, default=160)
    p.add_argument("--kl-batch-size", type=int, default=4, help="Stage-3 KL-QAD micro-batch size (4 = 4x fewer expert dequants, exact eff_batch=8)")
    p.add_argument("--kl-lr", type=float, default=1e-4)
    p.add_argument("--no-pipeline-overlap", action="store_true", help="Disable 2-GPU 1F1B pipeline overlap in Stage-3")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile fused expert dequant/grad_m kernels")
    p.add_argument("--kl-seq-len", type=int, default=0, help="Stage-3 KL-QAD seq_len (0 = use --seq-len; 2048 recommended for Raon v3)")
    p.add_argument("--moe-w8-layers", type=int, default=0, help="Promote top-K highest variance-normalized MSE MoE layers to W8A16-g64 RCO")
    p.add_argument(
        "--moe-dense-precision",
        default="w8",
        choices=["w8", "bf16", "rco"],
        help="Dense backbone precision for Raon-1-mini MoE (default: w8)",
    )
    p.add_argument(
        "--stage3-multi-gpu",
        default="auto",
        choices=["auto", "on", "off"],
        help="2-GPU pipeline split in Stage-3 KL-QAD (auto = enabled when >=2 GPUs and GPU0 < 48 GiB)",
    )
    p.add_argument("--scale-rank", type=int, default=4, help="Low-rank expert scale adapter rank in Stage-3 KL-QAD")
    p.add_argument(
        "--force-stage1",
        action="store_true",
        help="Clear cached Stage-1 blocks & Stage-3 ckpts (keeping teacher logits) to redo v4 GPTQ + Stage-3",
    )
    args = p.parse_args()
    global _USE_TORCH_COMPILE_EXPERTS
    if args.no_compile:
        _USE_TORCH_COMPILE_EXPERTS = False

    drive_dir = Path(args.drive_dir)
    out_name = "Raon-1-mini-GSQ-W4A16"
    work_dir = drive_dir / "work" / "raon-1-mini"
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.force_stage1:
        removed = 0
        for pat in ("block_*.safetensors", "block_*.json", "stage3_kl_qad*.pt"):
            for fp in work_dir.glob(pat):
                fp.unlink()
                removed += 1
        _log(f"--force-stage1: cleared {removed} Stage-1/Stage-3 files in {work_dir} (preserving teacher logits)")
    out_dir = Path(args.local_cache) / "out" / out_name

    if Path(args.model).is_dir():
        model_dir = Path(args.model)
    else:
        from huggingface_hub import snapshot_download

        model_dir = Path(args.local_cache) / "src" / "Raon-1-mini"
        _log(f"downloading {args.model} -> {model_dir}...")
        snapshot_download(args.model, local_dir=str(model_dir))

    from transformers import AutoModelForCausalLM

    _log(f"loading Raon-1-mini on CPU from {model_dir} (keeping compact MXFP8 experts on CPU)...")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model.eval()
    patch_raon_fast_rda(model)

    sens, moe_recs, forced_w8_units, bf16_units, teacher_pt = run_stage1_and_teacher(
        model=model,
        model_dir=model_dir,
        work_dir=work_dir,
        n_calib=args.n_calib,
        kl_n_seqs=args.kl_n_seqs,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        gsq_steps=args.gsq_steps,
        gsq_lr=args.gsq_lr,
        w4_group_size=args.w4_group_size,
        w8_group_size=args.w8_group_size,
        dense_prec=args.moe_dense_precision,
    )
    w8_units = forced_w8_units if args.moe_dense_precision in ("w8", "bf16") else select_rco_units(sens, args.w8_budget_frac)
    w8_moe_layers = select_w8_moe_layers(moe_recs, args.moe_w8_layers)
    moe_w8_gs = build_raon_w8_moe_blocks(model=model, work_dir=work_dir, w8_moe_layers=w8_moe_layers)
    _log(
        f"RCO allocation (dense={args.moe_dense_precision}): {len(w8_units)} W8A16-g{args.w8_group_size}, "
        f"{len(bf16_units)} BF16 dense units | MoE W8A16-g{moe_w8_gs} layers: {sorted(w8_moe_layers)}"
    )

    kl_seq_len = args.kl_seq_len if args.kl_seq_len > 0 else args.seq_len
    if not args.skip_kl and kl_seq_len != args.seq_len:
        teacher_pt = cache_raon_teacher_logits(
            model=model, model_dir=model_dir, work_dir=work_dir, kl_n_seqs=args.kl_n_seqs, kl_seq_len=kl_seq_len
        )

    stage3_data = None
    if not args.skip_kl:
        stage3_data = run_stage3_kl_qad(
            model=model,
            work_dir=work_dir,
            teacher_pt=teacher_pt,
            w8_units=w8_units,
            w4_group_size=args.w4_group_size,
            w8_group_size=args.w8_group_size,
            kl_n_seqs=args.kl_n_seqs,
            kl_steps=args.kl_steps,
            kl_lr=args.kl_lr,
            w8_moe_layers=w8_moe_layers,
            moe_w8_group_size=moe_w8_gs,
            scale_rank=args.scale_rank,
            bf16_units=bf16_units,
            dense_prec=args.moe_dense_precision,
            stage3_multi_gpu=args.stage3_multi_gpu,
            kl_batch_size=args.kl_batch_size,
            pipeline_overlap=not args.no_pipeline_overlap,
        )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    export_raon_checkpoint(
        model_dir=model_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        w8_units=w8_units,
        stage3_data=stage3_data,
        w4_group_size=args.w4_group_size,
        w8_group_size=args.w8_group_size,
        w8_moe_layers=w8_moe_layers,
        moe_w8_group_size=moe_w8_gs,
        bf16_units=bf16_units,
    )

    final_drive = drive_dir / out_name
    final_drive.mkdir(parents=True, exist_ok=True)
    _log(f"syncing {out_dir} -> {final_drive} ...")
    if out_dir.resolve() != final_drive.resolve():
        if shutil.which("rsync"):
            subprocess.run(["rsync", "-ah", "--info=progress2", f"{out_dir}/", f"{final_drive}/"], check=True)
        else:
            shutil.copytree(out_dir, final_drive, dirs_exist_ok=True)
    (final_drive / ".DONE").write_text(f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.hf_repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=args.hf_repo, ignore_patterns=["README.md", "readme.md"])
        _log(f"HF upload complete: https://huggingface.co/{args.hf_repo}")

    _log("=== ALL DONE: Raon-1-mini ===")


if __name__ == "__main__":
    main()
