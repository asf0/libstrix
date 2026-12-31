# SPDX-License-Identifier: GPL-3.0-only
"""Universal all-in-one `compressed-tensors` (W4A16-G32 + RCO W8A16-G128) GSQ-RCO
+ Act-Order GPTQ + Stage-3 KL-QAD overnight calibrator for Colab A100/G4/H100.

Supports all 6 target BF16 models in one resumable overnight queue, writing
100% stock-vLLM-compatible checkpoints (NVIDIA Marlin, AMD ROCm, and libstrix)
to Google Drive and cleaning up raw BF16 downloads between models:

  - bolt-e4b    : nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16  (Gemma4 Dense 42L)
  - gemma4-31b  : google/gemma-4-31B-it                     (Gemma4 Dense 60L)
  - qwen38-27b  : Qwen/Qwen3.8-27B                          (Qwen3.5 Dense 64L)
  - qwen36-35b  : Qwen/Qwen3.6-35B-A3B                      (Qwen3.5 MoE 40L, 256E)
  - gemma4-26b  : google/gemma-4-26B-A4B-it                 (Gemma4 MoE 30L, 128E)
  - lfm25-24b   : LiquidAI/LFM2.5-24B-A2B                   (LFM2.5 MoE 40L, 64E)

Usage on Colab (overnight unattended queue -> Google Drive):
    python3 /content/colab_universal_ct_gsq_rco.py \
        --queue bolt-e4b,gemma4-31b,qwen38-27b,qwen36-35b,gemma4-26b,lfm25-24b \
        --drive-dir /content/drive/MyDrive/strix-quants

Or single local model directory:
    python3 /content/colab_universal_ct_gsq_rco.py \
        --model /content/models/gemma-4-31B-it \
        --work-dir /content/drive/MyDrive/strix-quants/work/gemma4-31b \
        --out /content/out/gemma-4-31B-it-GSQ-W4A16
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import subprocess
import threading
import time
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _log(msg: str) -> None:
    print(f"[ct-gsq {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Model registry & per-architecture specs (verified against vLLM + transformers)
# ---------------------------------------------------------------------------

MODEL_QUEUE_PRESETS: dict[str, tuple[str, str]] = {
    "bolt-e4b": ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", "NVIDIA-Nemotron-3.5-Bolt-E4B-GSQ-W4A16"),
    "gemma4-31b": ("google/gemma-4-31B-it", "gemma-4-31B-it-GSQ-W4A16"),
    "muse-1.5-30b": ("meta-models/Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B-GSQ-W4A16"),
    "qwen38-27b": ("Qwen/Qwen3.8-27B", "Qwen3.8-27B-GSQ-W4A16"),
    "qwen36-35b": ("Qwen/Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B-GSQ-W4A16"),
    "gemma4-26b": ("google/gemma-4-26B-A4B-it", "gemma-4-26B-A4B-it-GSQ-W4A16"),
    "lfm25-24b": ("LiquidAI/LFM2.5-24B-A2B", "LFM2.5-24B-A2B-GSQ-W4A16"),
    "minicpm-v-4.7": ("openbmb/MiniCPM-V-4.7-35B-A3B", "MiniCPM-V-4.7-35B-A3B-GSQ-W4A16"),
    "flint-1.1": ("RecursiveSI/flint-v1.1", "flint-v1.1-GSQ-W4A16"),
}

# Every fused unit matches vLLM's `packed_modules_mapping` so mixed W4/W8 RCO
# never splits a fused linear (qkv_proj, gate_up_proj, in_proj_qkvz, w13).
ARCH_SPECS: dict[str, dict] = {
    "gemma4_text": {
        "cls_name": "Gemma4ForCausalLM",
        "layer_prefix": "model.language_model.layers",
        "strip_prefix": "model.language_model.",
        "final_norm_attr": "norm",
        "final_norm_key": "model.language_model.norm.weight",
        "fused_units": {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "o_proj": ["self_attn.o_proj"],
            "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
            "down_proj": ["mlp.down_proj"],
        },
        "experts_attr": "experts",
        "expert_key_names": ("gate_proj", "up_proj", "down_proj"),
        "ignore": [
            "lm_head",
            "re:.*vision_tower.*",
            "re:.*audio_tower.*",
            "re:.*embed_vision.*",
            "re:.*embed_audio.*",
            "re:.*per_layer.*",
            "re:.*router.*",
        ],
    },
    "qwen3_5_text": {
        "cls_name": "Qwen3_5ForCausalLM",
        "layer_prefix": "model.language_model.layers",
        "strip_prefix": "model.language_model.",
        "final_norm_attr": "norm",
        "final_norm_key": "model.language_model.norm.weight",
        "fused_units": {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "o_proj": ["self_attn.o_proj"],
            "in_proj_qkvz": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
            "gdn_out": ["linear_attn.out_proj"],
            "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
            "down_proj": ["mlp.down_proj"],
        },
        "experts_attr": None,
        "expert_key_names": ("gate_proj", "up_proj", "down_proj"),
        "ignore": [
            "lm_head",
            "re:.*visual.*",
            "re:.*vision.*",
            "re:.*mtp.*",
            "re:.*in_proj_a$",
            "re:.*in_proj_b$",
        ],
    },
    "qwen3_5_moe_text": {
        "cls_name": "Qwen3_5MoeForCausalLM",
        "layer_prefix": "model.language_model.layers",
        "strip_prefix": "model.language_model.",
        "final_norm_attr": "norm",
        "final_norm_key": "model.language_model.norm.weight",
        "fused_units": {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "o_proj": ["self_attn.o_proj"],
            "in_proj_qkvz": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
            "gdn_out": ["linear_attn.out_proj"],
            "shared_gu": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
            "shared_dn": ["mlp.shared_expert.down_proj"],
        },
        "experts_attr": "mlp.experts",
        "expert_key_names": ("gate_proj", "up_proj", "down_proj"),
        "ignore": [
            "lm_head",
            "re:.*visual.*",
            "re:.*vision.*",
            "re:.*vpm.*",
            "re:.*merger.*",
            "re:.*mtp.*",
            "re:.*in_proj_a$",
            "re:.*in_proj_b$",
            "re:.*shared_expert_gate$",
            "re:.*mlp\\.gate$",
        ],
    },
    "muse_glimmer_text": {
        "cls_name": "MuseGlimmerTextModel",
        "wrap_causal_lm": True,
        "layer_prefix": "model.language_model.layers",
        "strip_prefix": "model.language_model.",
        "final_norm_attr": "norm",
        "final_norm_key": "model.language_model.norm.weight",
        "fused_units": {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "out_gate": ["self_attn.gate_proj"],
            "o_proj": ["self_attn.o_proj"],
            "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
            "down_proj": ["mlp.down_proj"],
        },
        "experts_attr": None,
        "expert_key_names": ("gate_proj", "up_proj", "down_proj"),
        "ignore": [
            "lm_head",
            "re:.*vision.*",
        ],
    },
    "lfm2_moe": {
        "cls_name": "Lfm2MoeForCausalLM",
        "layer_prefix": "model.layers",
        "strip_prefix": "",
        "final_norm_attr": "embedding_norm",
        "final_norm_key": "model.embedding_norm.weight",
        "fused_units": {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "out_proj": ["self_attn.out_proj"],
            "conv_in": ["conv.in_proj"],
            "conv_out": ["conv.out_proj"],
            "ff_w13": ["feed_forward.w1", "feed_forward.w3"],
            "ff_w2": ["feed_forward.w2"],
        },
        "experts_attr": "feed_forward.experts",
        "expert_key_names": ("w1", "w3", "w2"),
        "ignore": [
            "lm_head",
            "re:.*feed_forward\\.gate$",
        ],
    },
    "flint": {
        "cls_name": "FlintForCausalLM",
        "attn_impl_override": "eager",
        "layer_prefix": "model.layers",
        "strip_prefix": "",
        "final_norm_attr": "norm",
        "final_norm_key": "model.norm.weight",
        "fused_units": {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "o_proj": ["self_attn.o_proj"],
            "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
            "down_proj": ["mlp.down_proj"],
            "shared_gu": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
            "shared_dn": ["mlp.shared_expert.down_proj"],
        },
        "experts_attr": "mlp.experts",
        "expert_key_names": ("gate_proj", "up_proj", "down_proj"),
        "ignore": [
            "lm_head",
            "re:.*mlp\\.gate$",
        ],
    },
}


# ---------------------------------------------------------------------------
# 2. Exact `compressed-tensors` pack-quantized bit-packing + Act-Order GPTQ
# ---------------------------------------------------------------------------


def pack_sym_int_to_int32(q_signed: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Pack signed symmetric integer weights [..., K] -> [..., K//pf] int32 (uint4b8 / uint8b128)."""
    assert num_bits in (4, 8)
    orig_prefix = q_signed.shape[:-1]
    K = q_signed.shape[-1]
    pf = 32 // num_bits
    assert K % pf == 0, f"K={K} must be divisible by {pf}"
    bias = 1 << (num_bits - 1)
    mask = (1 << num_bits) - 1
    u = (q_signed.to(torch.int32) + bias).clamp(0, mask).view(*orig_prefix, K // pf, pf)
    packed = torch.zeros((*orig_prefix, K // pf), dtype=torch.int32, device=q_signed.device)
    for i in range(pf):
        packed |= u[..., i] << (num_bits * i)
    return packed.contiguous()


def unpack_int32_to_sym_int(packed: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Inverse of `pack_sym_int_to_int32`: [..., K//pf] int32 -> [..., K] int8 signed."""
    assert num_bits in (4, 8)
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
    """Symmetric group quant [N, K] -> (q_signed [N, K] int8, scale [N, K//g] bf16)."""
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


_GPTQ_CLIP_RATIOS = tuple(1.0 - 0.02 * i for i in range(16))  # 1.0 .. 0.70


def _bf16_scale_f32(s: torch.Tensor) -> torch.Tensor:
    return torch.where(s > 0, s, torch.ones_like(s)).to(torch.bfloat16).float()


@torch.no_grad()
def _group_scale_batched(w: torch.Tensor, h_diag: torch.Tensor | None = None) -> torch.Tensor:
    """w [B, N, G] fp32 -> bf16-exact fp32 scale [B, N, 1] via 16-pt H-weighted clip search in [-8, 7]."""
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
def _block_actorder_perm(diag_orig: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-preserving Act-Order permutation for static contiguous groups (zero g_idx, 100% Marlin compatible)."""
    B, K = diag_orig.shape
    G = K // group_size
    dg = diag_orig.view(B, G, group_size)
    in_perm = torch.argsort(dg, dim=-1, descending=True)
    g_score = dg.amax(dim=-1)
    g_perm = torch.argsort(g_score, dim=-1, descending=True)
    in_perm_ordered = torch.gather(in_perm, 1, g_perm.unsqueeze(-1).expand(B, G, group_size))
    col_perm = (g_perm.unsqueeze(-1) * group_size + in_perm_ordered).reshape(B, K)
    return col_perm, g_perm


@torch.no_grad()
def _cd_refine_w4_batched(
    W_orig: torch.Tensor,
    H_damped: torch.Tensor,
    Q_int: torch.Tensor,
    s_bf16: torch.Tensor,
    group_size: int,
    cd_passes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blocked vectorized Hessian Coordinate Descent + exact full-H_gg BF16 scale re-solve ([-8, 7])."""
    B, N, K = W_orig.shape
    G = K // group_size
    if cd_passes <= 0:
        return Q_int, s_bf16
    Q = Q_int.float().clone()
    S = s_bf16.float().clone()
    W_q = (Q.view(B, N, G, group_size) * S.unsqueeze(-1)).view(B, N, K)
    R = torch.bmm(W_q - W_orig, H_damped)
    h_diag = torch.diagonal(H_damped, dim1=1, dim2=2).clamp_min(1e-12)
    h_diag_inv = 1.0 / h_diag

    for _ in range(cd_passes):
        for g in range(G):
            c0 = g * group_size
            c1 = c0 + group_size
            sg = S[:, :, g]
            sg_safe = sg.clamp_min(1e-12)
            H_gg = H_damped[:, c0:c1, c0:c1]
            H_g_all = H_damped[:, c0:c1, :]
            delta_g = torch.zeros((B, N, group_size), dtype=torch.float32, device=W_orig.device)
            R_g = R[:, :, c0:c1].clone()
            for j in range(group_size):
                col = c0 + j
                q_old = Q[:, :, col]
                delta_w = -R_g[:, :, j] * h_diag_inv[:, col].unsqueeze(1)
                q_new = (q_old + delta_w / sg_safe).round().clamp(-8.0, 7.0)
                dq = q_new - q_old
                if (dq != 0).any():
                    dw = dq * sg
                    Q[:, :, col] = q_new
                    delta_g[:, :, j] = dw
                    R_g.add_(dw.unsqueeze(-1) * H_gg[:, j, :].unsqueeze(1))
            if (delta_g != 0).any():
                R.add_(torch.bmm(delta_g, H_g_all))

        # Exact full-H_gg scale re-solve per group, rounded to BF16
        for g in range(G):
            c0 = g * group_size
            c1 = c0 + group_size
            qg = Q[:, :, c0:c1]
            H_gg = H_damped[:, c0:c1, c0:c1]
            qH = torch.bmm(qg, H_gg)
            denom = (qH * qg).sum(dim=-1).clamp_min(1e-12)
            sg_old = S[:, :, g]
            R_other = R[:, :, c0:c1] - sg_old.unsqueeze(-1) * qH
            s_opt = -(R_other * qg).sum(dim=-1) / denom
            s_cand = s_opt.clamp_min(1e-7).to(torch.bfloat16).float()
            ds = s_cand - sg_old
            delta_loss = ds * (2.0 * (R[:, :, c0:c1] * qg).sum(dim=-1) + ds * denom)
            accept = (s_opt > 0) & (delta_loss < 0)
            if accept.any():
                ds_acc = torch.where(accept, ds, torch.zeros_like(ds))
                S[:, :, g] = sg_old + ds_acc
                R.add_(torch.bmm(ds_acc.unsqueeze(-1) * qg, H_damped[:, c0:c1, :]))

    return Q.round().clamp(-8, 7).to(torch.int8), S.to(torch.bfloat16).contiguous()


@torch.no_grad()
def _gptq_batched_w4(
    w: torch.Tensor,
    h: torch.Tensor,
    group: int,
    damp: float = 0.01,
    block: int = 128,
    h_scale: bool = True,
    per_expert_damp: torch.Tensor | None = None,
    intra_actorder: bool = False,
    cd_passes: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-group dynamic H-scale batched GPTQ in [-8, 7] (+ optional block Act-Order & Hessian CD)."""
    b, n, k = w.shape
    dev = w.device
    w_orig = w.clone() if cd_passes > 0 else None
    h_diag_orig = torch.diagonal(h, dim1=1, dim2=2).clamp_min(0.0).clone()
    hd = torch.diagonal(h, dim1=1, dim2=2)
    hd[hd == 0] = 1.0
    mean = hd.mean(dim=1, keepdim=True)
    damp_t = (
        per_expert_damp.to(dtype=hd.dtype, device=hd.device)
        if per_expert_damp is not None
        else torch.full((b, 1), float(damp), dtype=hd.dtype, device=dev)
    )

    col_perm = None
    g_perm = None
    if intra_actorder:
        col_perm, g_perm = _block_actorder_perm(h_diag_orig, group)
        w = torch.gather(w, 2, col_perm.unsqueeze(1).expand(b, n, k)).contiguous()
        h_diag_p = torch.gather(h_diag_orig, 1, col_perm)
        h_p = torch.gather(h, 1, col_perm.unsqueeze(2).expand(b, k, k))
        h_p = torch.gather(h_p, 2, col_perm.unsqueeze(1).expand(b, k, k)).contiguous()
    else:
        h_diag_p = h_diag_orig
        h_p = h

    # Per-expert 2D Cholesky + inverse (safe on ROCm gfx1201 + isolates ill-conditioned experts)
    u = torch.empty_like(h_p)
    h_damped_orig = torch.empty_like(h) if cd_passes > 0 else None
    eye_k = torch.eye(k, dtype=h.dtype, device=dev)
    for idx in range(b):
        hi = h_p[idx]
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
        if h_damped_orig is not None:
            if intra_actorder:
                h_d = h[idx].clone()
                h_d.diagonal().add_(added * m_i)
                h_damped_orig[idx] = h_d
            else:
                h_damped_orig[idx] = hi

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
                hd_g = h_diag_p[:, col : col + group].unsqueeze(1) if h_scale else None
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

    s_bf16 = scales.to(torch.bfloat16).contiguous()
    if intra_actorder and col_perm is not None and g_perm is not None:
        inv_col = torch.argsort(col_perm, dim=1)
        inv_g = torch.argsort(g_perm, dim=1)
        q = torch.gather(q, 2, inv_col.unsqueeze(1).expand(b, n, k)).contiguous()
        s_bf16 = torch.gather(s_bf16, 2, inv_g.unsqueeze(1).expand(b, n, k // group)).contiguous()
    if cd_passes > 0 and w_orig is not None and h_damped_orig is not None:
        q, s_bf16 = _cd_refine_w4_batched(w_orig, h_damped_orig, q, s_bf16, group, cd_passes)
    return q, s_bf16


@torch.no_grad()
def _search_swiglu_smooth_batched(
    w2_f: torch.Tensor,
    act_rms: torch.Tensor,
    counts: torch.Tensor,
    group: int,
    h_scale: bool = True,
    alphas: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8),
    clamp: tuple[float, float] = (0.25, 4.0),
    w_balance: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel exact up/down diagonal folding search (zero runtime overhead, stock-vLLM safe)."""
    e, h, inter = w2_f.shape
    ng = inter // group
    dead = counts.to(w2_f.device) == 0
    act_clamped = act_rms.clamp_min(1e-6)
    med = act_clamped.median(dim=1, keepdim=True).values
    act_rms_sq = act_rms.square().unsqueeze(1)
    base = act_clamped / med
    w_base = None
    if w_balance:
        w_rms = w2_f.square().mean(dim=1).sqrt().clamp_min(1e-6)
        w_med = w_rms.median(dim=1, keepdim=True).values
        w_base = w_rms / w_med
    candidates: list[tuple[float, float]] = [(a, 0.0) for a in alphas]
    if w_balance:
        candidates.extend(
            [
                (0.25, 0.25),
                (0.35, 0.25),
                (0.5, 0.25),
                (0.5, 0.5),
                (0.65, 0.35),
                (0.75, 0.25),
            ]
        )
    best_err = torch.full((e,), float("inf"), device=w2_f.device)
    best_s = torch.ones_like(act_rms)
    best_alpha = torch.zeros(e, device=w2_f.device)
    for alpha, beta_w in candidates:
        s = base.pow(alpha)
        if beta_w > 0.0 and w_base is not None:
            s = s / w_base.pow(beta_w)
        s = s.clamp(clamp[0], clamp[1])
        s[dead] = 1.0
        w2_g = torch.empty((e * ng, h, group), dtype=w2_f.dtype, device=w2_f.device)
        w2_g.view(e, ng, h, group).copy_(w2_f.view(e, h, ng, group).permute(0, 2, 1, 3))
        w2_g.mul_(s.view(e, ng, group).unsqueeze(1).reshape(e * ng, 1, group))
        hd = (
            (act_rms / s).square().view(e, 1, ng, group).transpose(1, 2).reshape(e * ng, 1, group)
            if h_scale
            else None
        )
        sg = _group_scale_batched(w2_g, hd)
        w2_g.div_(sg).round_().clamp_(-8, 7).mul_(sg)
        q = w2_g.view(e, ng, h, group).permute(0, 2, 1, 3).reshape(e, h, inter)
        err = q.div_(s.unsqueeze(1)).sub_(w2_f).square_().mul_(act_rms_sq).sum(dim=(1, 2))
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better.unsqueeze(1), s, best_s)
        best_alpha = torch.where(better, torch.full_like(best_alpha, alpha), best_alpha)
    best_s = torch.where(dead.unsqueeze(1), torch.ones_like(best_s), best_s)
    best_alpha = torch.where(dead, torch.zeros_like(best_alpha), best_alpha)
    return best_s, best_alpha


@torch.no_grad()
def quantize_moe_experts_v4(
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    act_fn,
    xs_cpu: torch.Tensor,
    topk_ids_cpu: torch.Tensor,
    group_size: int,
    dev: torch.device,
    damp: float = 0.01,
    shrink_k: float = 128.0,
    smooth: bool = True,
    h_scale: bool = True,
    intra_actorder: bool = False,
    cd_passes: int = 0,
    swiglu_w_balance: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Batched static-group dynamic H-scale GPTQ + SwiGLU smooth + quantized-gate_up H_dn ([-8, 7]).

    Processes experts in chunks so peak VRAM stays <2 GiB even on 256E-512E MoE models.
    """
    E, n2i, H_dim = w13_all.shape
    I_dim = n2i // 2
    flat = topk_ids_cpu.reshape(-1).long()
    valid = (flat >= 0) & (flat < E)
    tok_all = torch.arange(topk_ids_cpu.size(0), dtype=torch.long).repeat_interleave(topk_ids_cpu.size(1))
    flat_v = flat[valid]
    tok_v = tok_all[valid]
    order = torch.argsort(flat_v, stable=True)
    counts = torch.bincount(flat_v, minlength=E)
    starts = torch.cumsum(counts, 0) - counts
    total_tokens = int(counts.sum().item())

    # Exact token-weighted global mean H13 via one streamed matmul
    h13_global = torch.zeros((H_dim, H_dim), dtype=torch.float32, device=dev)
    if total_tokens > 0:
        tok_mult = torch.bincount(tok_v, minlength=xs_cpu.size(0)).float()
        bs = 16384
        for t0 in range(0, xs_cpu.size(0), bs):
            t1 = min(xs_cpu.size(0), t0 + bs)
            m = tok_mult[t0:t1].to(dev)
            if float(m.sum().item()) == 0.0:
                continue
            xb = xs_cpu[t0:t1].to(dev).float()
            h13_global.addmm_((xb * m.unsqueeze(1)).t(), xb)
        h13_global.div_(float(total_tokens))

    chunk_e = 64 if H_dim <= 2560 else 32
    gu_p_chunks, gu_s_chunks, dn_p_chunks, dn_s_chunks = [], [], [], []
    smooth_alpha_sum = 0.0
    smooth_alpha_cnt = 0

    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        ce = e1 - e0
        w13_orig = w13_all[e0:e1].to(dev).float()
        w2_orig = w2_all[e0:e1].to(dev).float()
        counts_c = counts[e0:e1]

        h13 = torch.zeros((ce, H_dim, H_dim), dtype=torch.float32, device=dev)
        act_rms = torch.zeros((ce, I_dim), dtype=torch.float32, device=dev)
        for j in range(ce):
            ex = e0 + j
            c = int(counts[ex].item())
            if c == 0:
                if shrink_k > 0.0 and total_tokens > 0:
                    h13[j].copy_(h13_global)
                continue
            rows = tok_v[order[starts[ex] : starts[ex] + c]]
            # Chunk large expert activations to avoid huge temporary GPU tensors
            sq_sum = torch.zeros((I_dim,), dtype=torch.float32, device=dev)
            for r0 in range(0, c, 16384):
                r1 = min(c, r0 + 16384)
                xe = xs_cpu.index_select(0, rows[r0:r1]).to(dev).float()
                h13[j].addmm_(xe.t(), xe)
                gu_fp = xe @ w13_orig[j].t()
                a_fp = act_fn(gu_fp[:, :I_dim]) * gu_fp[:, I_dim:]
                sq_sum.add_(a_fp.square().sum(dim=0))
            h13[j].div_(float(c))
            act_rms[j] = (sq_sum / float(c)).sqrt()
            if shrink_k > 0.0 and total_tokens > 0:
                alpha = shrink_k / (float(c) + shrink_k)
                h13[j].mul_(1.0 - alpha).add_(h13_global, alpha=alpha)

        if smooth:
            smooth_s, smooth_alphas = _search_swiglu_smooth_batched(
                w2_orig, act_rms, counts_c, group_size, h_scale=h_scale, w_balance=swiglu_w_balance
            )
            w13_work = w13_orig.clone()
            w13_work[:, I_dim:, :] /= smooth_s.unsqueeze(2)
            w2_work = w2_orig * smooth_s.unsqueeze(1)
            act_mask = counts_c.to(dev) > 0
            if bool(act_mask.any()):
                smooth_alpha_sum += float(smooth_alphas[act_mask].sum().item())
                smooth_alpha_cnt += int(act_mask.sum().item())
        else:
            w13_work = w13_orig.clone()
            w2_work = w2_orig.clone()

        q13_c, s13_c = _gptq_batched_w4(
            w13_work, h13, group_size, damp=damp, h_scale=h_scale, intra_actorder=intra_actorder, cd_passes=cd_passes
        )
        del h13, w13_work, w13_orig

        # Compute H_dn from ALREADY-QUANTIZED gate_up activations (exact GPTQ cascade)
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
                a_q = act_fn(gu_q[:, :I_dim]) * gu_q[:, I_dim:]
                h2[j].addmm_(a_q.t(), a_q)
            h2[j].div_(float(c))
        del deq13_c

        damp2 = None
        if shrink_k > 0.0:
            cf = counts_c.to(device=dev, dtype=torch.float32)
            damp2 = damp + 0.1 * (shrink_k / (cf + shrink_k))
            damp2 = torch.where(cf > 0, damp2, torch.full_like(damp2, damp)).unsqueeze(1)
        q2_c, s2_c = _gptq_batched_w4(
            w2_work,
            h2,
            group_size,
            damp=damp,
            h_scale=h_scale,
            per_expert_damp=damp2,
            intra_actorder=intra_actorder,
            cd_passes=cd_passes,
        )
        del h2, w2_work, w2_orig

        gu_p_chunks.append(pack_sym_int_to_int32(q13_c, 4).cpu())
        gu_s_chunks.append(s13_c.cpu())
        dn_p_chunks.append(pack_sym_int_to_int32(q2_c, 4).cpu())
        dn_s_chunks.append(s2_c.cpu())
        del q13_c, s13_c, q2_c, s2_c

    del h13_global
    cnts_sorted = sorted(int(x) for x in counts.tolist())
    stats = {
        "min_tok": cnts_sorted[0],
        "med_tok": cnts_sorted[E // 2],
        "max_tok": cnts_sorted[-1],
        "smooth_alpha": (smooth_alpha_sum / smooth_alpha_cnt) if smooth_alpha_cnt > 0 else 0.0,
    }
    return (
        torch.cat(gu_p_chunks, dim=0),
        torch.cat(gu_s_chunks, dim=0),
        torch.cat(dn_p_chunks, dim=0),
        torch.cat(dn_s_chunks, dim=0),
        stats,
    )


def build_quantization_config(
    spec: dict,
    w8_units: set[tuple[int, str]],
    w4_group_size: int = 32,
    w8_group_size: int = 128,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 128,
    bf16_units: set[tuple[int, str]] | None = None,
) -> dict:
    """Build stock vLLM-compatible `compressed-tensors` quantization_config (Dense + Per-Layer MoE W8 RCO)."""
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
    lp = spec["layer_prefix"]
    exp_attr = spec["experts_attr"]
    fused_units = spec["fused_units"]
    w8_targets: list[str] = []
    if w8_units:
        for layer_idx, unit_name in sorted(w8_units):
            for proj in fused_units[unit_name]:
                w8_targets.append(f"{lp}.{layer_idx}.{proj}")

    ignore_list = list(spec["ignore"])
    if bf16_units:
        for layer_idx, unit_name in sorted(bf16_units):
            for proj in fused_units[unit_name]:
                ignore_list.append(f"{lp}.{layer_idx}.{proj}")

    moe_w8_targets: list[str] = []
    if w8_moe_layers and exp_attr:
        for l_idx in sorted(w8_moe_layers):
            moe_w8_targets.append(f"re:^{re.escape(lp)}\\.{l_idx}\\.{re.escape(exp_attr)}\\..*$")

    if moe_w8_targets and moe_w8_group_size == w8_group_size:
        w8_targets.extend(moe_w8_targets)
        moe_w8_targets = []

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
    return {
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


# ---------------------------------------------------------------------------
# 3. Differentiable GSQ (Stage 1), FrozenScaleCTLinear & FrozenPackedExpertsW4 (Stage 3)
# ---------------------------------------------------------------------------


class GSQLinearW4(nn.Module):
    def __init__(self, orig_linear: nn.Linear, group_size: int = 32) -> None:
        super().__init__()
        w_bf16 = orig_linear.weight.detach().to(torch.bfloat16)
        N, K = w_bf16.shape
        self.N, self.K = N, K
        self.group_size = group_size
        self.qmin = -8.0
        self.qmax = 7.0
        self.register_buffer("bias_buf", orig_linear.bias.detach().clone() if orig_linear.bias is not None else None)
        q_init, s_init = quantize_rtn_sym(w_bf16, num_bits=4, group_size=group_size, mse_grid=True)
        z_init = (
            w_bf16.float().view(N, K // group_size, group_size) / s_init.float().clamp_min(1e-8).unsqueeze(-1)
        ).view(N, K)
        self.z = nn.Parameter(z_init)
        self.register_buffer("s_init", s_init.float())
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))
        self.register_buffer("rtn_q", q_init)
        self.register_buffer("rtn_s", s_init)

    def _quant_ste(self) -> torch.Tensor:
        s_eff = self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_bf16 = s_eff.to(torch.bfloat16)
        s_ste = s_eff + (s_bf16.float() - s_eff).detach()
        zg = self.z.view(self.N, self.K // self.group_size, self.group_size)
        q_val = torch.round(zg).clamp(self.qmin, self.qmax)
        q_ste = zg + (q_val - zg).detach()
        return (q_ste * s_ste.unsqueeze(-1)).view(self.N, self.K).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._quant_ste(), self.bias_buf)

    @torch.no_grad()
    def export_quant(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = (self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()
        zg = self.z.view(self.N, self.K // self.group_size, self.group_size)
        q = torch.round(zg).clamp(self.qmin, self.qmax).to(torch.int8).view(self.N, self.K).contiguous()
        return q, s


class FrozenScaleCTLinear(nn.Module):
    def __init__(
        self,
        q_packed: torch.Tensor,
        s_bf16: torch.Tensor,
        num_bits: int,
        group_size: int,
        bias: torch.Tensor | None = None,
        cache_int8: bool = False,
    ) -> None:
        super().__init__()
        self.num_bits = num_bits
        self.group_size = group_size
        self.cache_int8 = cache_int8
        if cache_int8:
            # Unpack once on >=60 GiB GPUs (eliminates ~2,000 Python bit-unpacks in Stage 3 -> ~2.5x faster!)
            self.register_buffer("q_i8", unpack_int32_to_sym_int(q_packed, num_bits))
            self.q_packed = None
        else:
            self.register_buffer("q_packed", q_packed)
            self.q_i8 = None
        self.register_buffer("s_init", s_bf16.to(torch.bfloat16))
        self.s_delta = nn.Parameter(torch.zeros(s_bf16.shape, dtype=torch.float32, device=q_packed.device))
        self.register_buffer("bias_buf", bias)

    def _dequant(self) -> torch.Tensor:
        q_signed = self.q_i8 if self.cache_int8 else unpack_int32_to_sym_int(self.q_packed, self.num_bits)
        N, K = q_signed.shape
        s_eff = self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_bf16 = s_eff.to(torch.bfloat16)
        s_ste = (s_eff + (s_bf16.float() - s_eff).detach()).to(torch.bfloat16)
        return (
            q_signed.to(torch.bfloat16).view(N, K // self.group_size, self.group_size) * s_ste.unsqueeze(-1)
        ).view(N, K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._dequant(), self.bias_buf)

    @torch.no_grad()
    def current_scale_bf16(self) -> torch.Tensor:
        return (self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()


_GROUPED_MM_OK: bool | None = None
_GROUPED_MM_2D2D_OK: bool | None = None


class _GroupedMMFrozenW(torch.autograd.Function):
    """Differentiable grouped matmul Y_e = X_e @ W_e^T for frozen 3D W [E, N, K]."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w, offs)
        return torch._grouped_mm(x.contiguous(), w.transpose(-2, -1), offs=offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w, offs = ctx.saved_tensors
        grad_x = torch._grouped_mm(grad_out.contiguous(), w, offs=offs)
        return grad_x, None, None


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
            x_ref = x.detach().clone().requires_grad_(True)
            chunks = [F.linear(x_ref[a:b], w[e]) for e, (a, b) in enumerate([(0, 5), (5, 5), (5, 11), (11, 16)]) if b > a]
            y_ref = torch.cat(chunks, dim=0)
            y_ref.sum().backward()
            ok = (
                (y.detach() - y_ref.detach()).abs().max().item() < 5e-2
                and (x.grad - x_ref.grad).abs().max().item() < 5e-2
            )
        _GROUPED_MM_OK = bool(ok)
        _log(f"FrozenPackedExpertsW4: torch._grouped_mm self-test {'PASSED (fast path enabled)' if ok else 'FAILED (using loop fallback)'}")
    except Exception as exc:
        _log(f"FrozenPackedExpertsW4: torch._grouped_mm unavailable ({exc!r}), using vectorized fallback")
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
        _log(f"FrozenPackedExpertsW4: torch._grouped_mm 2D×2D->3D self-test {'PASSED' if ok else 'FAILED (loop grad fallback)'}")
    except Exception as exc:
        _log(f"FrozenPackedExpertsW4: torch._grouped_mm 2D×2D->3D unavailable ({exc!r}), using loop grad fallback")
        _GROUPED_MM_2D2D_OK = False
    return _GROUPED_MM_2D2D_OK


@torch.no_grad()
def _unpack_experts_wn_i8(packed: torch.Tensor, group_size: int, num_bits: int = 4) -> torch.Tensor:
    """Unpack int32 W4/W8 [E, N, K//pf] -> int8 signed shaped [E, N, K//group_size, group_size].

    Uses zero-copy uint8 view to avoid allocating multi-GiB int32/int16 temporaries on 32 GB GPUs.
    """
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
    """Vectorized unpack + dequant of all E W4/W8 experts [E, N, K//pf] -> [E, N, K] BF16 in 1 GPU op."""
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
                f"FrozenPackedExpertsW4: fused torch.compile dequant/grad_m "
                f"{'ENABLED (parity verified)' if ok else 'FAILED parity (using eager fallback)'}"
            )
        except Exception as exc:
            _log(f"FrozenPackedExpertsW4: torch.compile unavailable ({exc!r}), using chunked eager fallback")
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
    """Pre-compile fused Triton kernels on the main thread before any 2-GPU 1F1B worker threads start."""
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
    # Chunked eager fallback (avoids giant full-[E,N,K] int8 allocation)
    E, N, Kp = packed.shape
    pf = 32 // num_bits
    K = Kp * pf
    G = K // group_size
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


@torch.no_grad()
def _apply_full_scale_bf16(s_init: torch.Tensor, s_delta: torch.Tensor | None) -> torch.Tensor:
    if s_delta is None:
        return s_init.to(torch.bfloat16).contiguous()
    m = (1.0 + s_delta.float()).clamp(0.5, 2.0)
    return (s_init.float() * m).to(torch.bfloat16).contiguous()


class _GroupedMMW4FullScale(torch.autograd.Function):
    """Differentiable grouped matmul with full per-group [E, N, G] scale deltas (Universal v4.5)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        s_init: torch.Tensor,
        s_delta: torch.Tensor,
        offs: torch.Tensor,
        group_size: int,
        num_bits: int,
    ) -> torch.Tensor:
        _E, N, _Kp = packed.shape
        x_bf = x.to(torch.bfloat16).contiguous()
        m = (1.0 + s_delta.float()).clamp(0.5, 2.0)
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
        ctx.save_for_backward(x_bf, packed, s_init, s_delta, offs)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf, packed, s_init, s_delta, offs = ctx.saved_tensors
        group_size = ctx.group_size
        num_bits = ctx.num_bits
        E, N, Kp = packed.shape
        K = Kp * (32 // num_bits)
        G = K // group_size

        m_raw = 1.0 + s_delta.float()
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

        grad_s_delta = None
        if ctx.needs_input_grad[3]:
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
            grad_s_delta = grad_m.mul_(clamp_mask).to(s_delta.dtype)

        return grad_x, None, None, grad_s_delta, None, None, None


class _GroupedMMW4Scale(torch.autograd.Function):
    """Differentiable grouped matmul Y_e = X_e @ W_e^T with packed W4/W8 + rank-r factorized scales (MoE v3).

    m = clamp(1 + d_row[E,N,1] + d_col[E,1,G] + U[E,N,r] @ V[E,r,G], 0.5, 2.0).
    Zero [E, N, K] BF16 weights saved across layers; supports exact grad_x, grad_d_row, grad_d_col, grad_u, grad_v.
    """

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
                dw = torch._grouped_mm(g_out.t(), x_bf, offs=offs)  # [E, N, K] bf16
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


class FrozenPackedExpertsW4(nn.Module):
    """Drop-in replacement for Gemma4TextExperts / Qwen3_5MoeExperts / Lfm2MoeExperts / FlintExperts.

    Supports both W4A16-g32 and per-layer W8A16-g128/g64 RCO experts (`num_bits` in {4, 8}).
    When `trainable_scales=True` (Stage-3 KL-QAD v3), learns additive + rank-r factorized
    scale deltas `d_row[E, N, 1] + d_col[E, 1, G] + U[E, N, r] @ V[E, r, G]` folded into
    standard `[E, N, G]` BF16 `weight_scale` tensors at export (zero extra bytes).
    """

    def __init__(
        self,
        num_experts: int,
        act_fn,
        gu_packed: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_packed: torch.Tensor,
        dn_scale: torch.Tensor,
        group_size: int = 32,
        trainable_scales: bool = False,
        num_bits: int = 4,
        scale_rank: int = 0,
        scale_mode: str = "factorized",
    ) -> None:
        super().__init__()
        assert scale_mode in ("factorized", "full")
        self.num_experts = num_experts
        self.act_fn = act_fn
        self.group_size = group_size
        self.num_bits = num_bits
        self.scale_rank = scale_rank
        self.scale_mode = scale_mode
        self.trainable_scales = trainable_scales
        self.register_buffer("gu_packed", gu_packed)  # [E, 2I, H//pf] int32
        self.register_buffer("gu_scale", gu_scale)    # [E, 2I, H//g] bf16
        self.register_buffer("dn_packed", dn_packed)  # [E, H, I//pf] int32
        self.register_buffer("dn_scale", dn_scale)    # [E, H, I//g] bf16
        self.gu_d_row = self.gu_d_col = self.dn_d_row = self.dn_d_col = None
        self.gu_u = self.gu_v = self.dn_u = self.dn_v = None
        self.gu_s_delta = self.dn_s_delta = None
        if trainable_scales:
            E, N_gu, G_gu = gu_scale.shape
            _, N_dn, G_dn = dn_scale.shape
            dev = gu_scale.device
            if scale_mode == "full":
                self.gu_s_delta = nn.Parameter(torch.zeros(gu_scale.shape, dtype=torch.float32, device=dev))
                self.dn_s_delta = nn.Parameter(torch.zeros(dn_scale.shape, dtype=torch.float32, device=dev))
            else:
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

    @torch.no_grad()
    def current_scales_bf16(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scale_mode == "full":
            return (
                _apply_full_scale_bf16(self.gu_scale, self.gu_s_delta),
                _apply_full_scale_bf16(self.dn_scale, self.dn_s_delta),
            )
        return (
            _apply_factorized_scale_bf16(self.gu_scale, self.gu_d_row, self.gu_d_col, self.gu_u, self.gu_v),
            _apply_factorized_scale_bf16(self.dn_scale, self.dn_d_row, self.dn_d_col, self.dn_u, self.dn_v),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T, _H = hidden_states.shape
        K_top = top_k_index.shape[1]
        E = self.num_experts

        flat_e = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1)
        tok_all = torch.arange(T, device=hidden_states.device).unsqueeze(1).expand(T, K_top).reshape(-1)

        order = torch.argsort(flat_e, stable=False)
        e_sorted = flat_e[order]
        tok_sorted = tok_all[order]
        w_sorted = flat_w[order]

        x_sorted = hidden_states[tok_sorted]
        counts = torch.bincount(e_sorted, minlength=E)
        offs = counts.cumsum(0, dtype=torch.int32)

        if self.trainable_scales and torch.is_grad_enabled():
            if self.scale_mode == "full":
                gu_out = _GroupedMMW4FullScale.apply(
                    x_sorted, self.gu_packed, self.gu_scale, self.gu_s_delta, offs, self.group_size, self.num_bits
                )
                gate, up = gu_out.chunk(2, dim=-1)
                mid = self.act_fn(gate) * up
                out_sorted = _GroupedMMW4FullScale.apply(
                    mid, self.dn_packed, self.dn_scale, self.dn_s_delta, offs, self.group_size, self.num_bits
                )
            else:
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
                gate, up = gu_out.chunk(2, dim=-1)
                mid = self.act_fn(gate) * up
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
            if _check_grouped_mm(hidden_states.device):
                w_gu = _dequant_experts_wn_3d_fast(self.gu_packed, gu_s, self.group_size, num_bits=self.num_bits)
                gu_out = _GroupedMMFrozenW.apply(x_sorted, w_gu, offs)
                del w_gu
                gate, up = gu_out.chunk(2, dim=-1)
                mid = self.act_fn(gate) * up
                w_dn = _dequant_experts_wn_3d_fast(self.dn_packed, dn_s, self.group_size, num_bits=self.num_bits)
                out_sorted = _GroupedMMFrozenW.apply(mid, w_dn, offs)
                del w_dn
            else:
                w_gu = _dequant_experts_wn_3d_fast(self.gu_packed, gu_s, self.group_size, num_bits=self.num_bits)
                w_dn = _dequant_experts_wn_3d_fast(self.dn_packed, dn_s, self.group_size, num_bits=self.num_bits)
                counts_list = counts.tolist()
                out_chunks: list[torch.Tensor] = []
                pos = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    cur = x_sorted[pos : pos + cnt]
                    pos += cnt
                    gate, up = F.linear(cur, w_gu[e]).chunk(2, dim=-1)
                    mid = self.act_fn(gate) * up
                    out_chunks.append(F.linear(mid, w_dn[e]))
                del w_gu, w_dn
                out_sorted = torch.cat(out_chunks, dim=0) if out_chunks else x_sorted.new_empty((0, hidden_states.shape[-1]))

        out_sorted = out_sorted * w_sorted.unsqueeze(-1).to(out_sorted.dtype)
        final_hidden = torch.zeros_like(hidden_states)
        final_hidden.index_add_(0, tok_sorted, out_sorted.to(final_hidden.dtype))
        return final_hidden


# ---------------------------------------------------------------------------
# 4. Helpers & generic model loading (CPU BF16, zero vision/audio VRAM)
# ---------------------------------------------------------------------------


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


def detect_arch_spec(model_dir: Path) -> tuple[str, dict]:
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    tc = cfg_raw.get("text_config", cfg_raw)
    mtype = tc.get("model_type", cfg_raw.get("model_type"))
    if mtype not in ARCH_SPECS:
        raise ValueError(f"Unsupported model_type={mtype!r}; supported={list(ARCH_SPECS)}")
    return mtype, ARCH_SPECS[mtype]


class _TextCausalLMWrapper(nn.Module):
    """Wraps a bare TextModel (like MuseGlimmerTextModel) with an `lm_head` Linear."""

    def __init__(self, text_model: nn.Module, text_cfg) -> None:
        super().__init__()
        self.model = text_model
        self.lm_head = nn.Linear(int(text_cfg.hidden_size), int(text_cfg.vocab_size), bias=False)


def _find_rotary_emb(lm: nn.Module) -> tuple[str, nn.Module] | tuple[None, None]:
    for attr in ("rotary_emb", "pos_emb"):
        mod = getattr(lm, attr, None)
        if mod is not None:
            return attr, mod
    for cname, child in lm.named_children():
        if "rotary" in type(child).__name__.lower():
            return cname, child
    return None, None


def _reinit_non_persistent_buffers(model: nn.Module, text_cfg, mtype: str) -> None:
    """Re-initialize all non-persistent buffers that `to_empty()` leaves as garbage memory.

    Critical for `rotary_emb` / `pos_emb` (`inv_freq`, `original_inv_freq` in FP32)
    and Gemma4's `embed_tokens.embed_scale` / `embed_tokens_per_layer.embed_scale`.
    """
    lm = model.model
    # 1. Re-instantiate rotary / positional embedding modules freshly on CPU in FP32
    rot_attr, rot_mod = _find_rotary_emb(lm)
    if rot_mod is not None and rot_attr is not None:
        fresh = type(rot_mod)(config=text_cfg)
        setattr(lm, rot_attr, fresh)

    # 2. Re-initialize Gemma4 scaled-embedding non-persistent `embed_scale` buffers in FP32
    if hasattr(lm, "embed_tokens") and hasattr(lm.embed_tokens, "embed_scale"):
        scale_val = float(text_cfg.hidden_size) ** 0.5
        lm.embed_tokens.embed_scale = torch.tensor(scale_val, dtype=torch.float32)
    if hasattr(lm, "embed_tokens_per_layer") and hasattr(lm.embed_tokens_per_layer, "embed_scale"):
        ple_dim = int(getattr(text_cfg, "hidden_size_per_layer_input", 0) or 0)
        if ple_dim > 0:
            lm.embed_tokens_per_layer.embed_scale = torch.tensor(float(ple_dim) ** 0.5, dtype=torch.float32)

    # 3. Verify every non-persistent buffer is finite
    sd_keys = set(model.state_dict().keys())
    for bname, buf in model.named_buffers():
        if bname not in sd_keys:
            if not torch.isfinite(buf).all():
                raise RuntimeError(f"Non-persistent buffer {bname!r} is non-finite after re-init!")


class LayerDiskLoader:
    """Streams one BF16 decoder layer at a time from safetensors so 50–80 GB models use <4 GB CPU RAM."""

    def __init__(self, model_dir: Path, mtype: str, spec: dict, text_cfg) -> None:
        self.model_dir = model_dir
        self.mtype = mtype
        self.spec = spec
        self.text_cfg = text_cfg
        self.strip_pfx = spec["strip_prefix"]
        self.per_exp_re = re.compile(
            r"^model\.layers\.(\d+)\.(feed_forward|mlp)\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$"
        )
        layer_re = re.compile(r"^model\.layers\.(\d+)\.")
        self.layer_shards: dict[int, dict[str, list[str]]] = {}
        self.non_layer_shards: dict[str, list[str]] = {}

        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            wmap = json.loads(idx_path.read_text())["weight_map"]
            items = list(wmap.items())
        else:
            items = []
            for sf in sorted(model_dir.glob("*.safetensors")):
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        items.append((k, sf.name))

        for k, sf in items:
            if self.strip_pfx and not (k.startswith(self.strip_pfx) or k.startswith("lm_head.")):
                continue
            dst_k = k.replace(self.strip_pfx, "model.", 1) if (self.strip_pfx and k.startswith(self.strip_pfx)) else k
            m_l = layer_re.match(dst_k)
            if m_l:
                li = int(m_l.group(1))
                self.layer_shards.setdefault(li, {}).setdefault(sf, []).append(k)
            else:
                self.non_layer_shards.setdefault(sf, []).append(k)

    def _assign_tensor(self, root: nn.Module, dst_k: str, src_t: torch.Tensor, sd: dict) -> None:
        if src_t.dtype == torch.float32 and sd[dst_k].ndim == 1:
            parts = dst_k.split(".")
            parent = _get_submod(root, ".".join(parts[:-1]))
            leaf = parts[-1]
            if leaf in parent._buffers:
                parent._buffers[leaf] = src_t.clone()
            else:
                sd[dst_k].copy_(src_t.to(sd[dst_k].dtype))
        else:
            sd[dst_k].copy_(src_t.to(sd[dst_k].dtype))

    def load_non_layer(self, model: nn.Module) -> set[str]:
        sd = model.state_dict()
        loaded_keys: set[str] = set()
        for sf_name, keys in self.non_layer_shards.items():
            with safe_open(str(self.model_dir / sf_name), framework="pt", device="cpu") as f:
                for k in keys:
                    dst_k = k.replace(self.strip_pfx, "model.", 1) if (self.strip_pfx and k.startswith(self.strip_pfx)) else k
                    if dst_k in sd:
                        self._assign_tensor(model, dst_k, f.get_tensor(k), sd)
                        loaded_keys.add(dst_k)
        return loaded_keys

    def materialize_layer(self, model: nn.Module, l_idx: int, dev: torch.device, skip_experts: bool = False) -> nn.Module:
        layer = model.model.layers[l_idx]
        if skip_experts and self.spec["experts_attr"]:
            exp_mod = _get_submod(layer, self.spec["experts_attr"])
            if exp_mod is not None and hasattr(exp_mod, "gate_up_proj"):
                # Replace 3D expert tensors with tiny dummy buffers before materializing to avoid CPU spike
                exp_mod.gate_up_proj = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device="meta"), requires_grad=False)
                exp_mod.down_proj = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device="meta"), requires_grad=False)
        layer = layer.to_empty(device="cpu")
        model.model.layers[l_idx] = layer
        pfx = f"model.layers.{l_idx}."
        sd = layer.state_dict()
        for sf_name, keys in self.layer_shards.get(l_idx, {}).items():
            with safe_open(str(self.model_dir / sf_name), framework="pt", device="cpu") as f:
                for k in keys:
                    dst_full = k.replace(self.strip_pfx, "model.", 1) if (self.strip_pfx and k.startswith(self.strip_pfx)) else k
                    if self.mtype == "flint" and dst_full.endswith(".self_attn.softmax_offset"):
                        dst_full = dst_full[: -len("softmax_offset")] + "sinks"
                    rel = dst_full[len(pfx) :]
                    if skip_experts and self.spec["experts_attr"] and rel.startswith(self.spec["experts_attr"] + "."):
                        continue
                    if rel in sd:
                        self._assign_tensor(layer, rel, f.get_tensor(k), sd)
                        continue
                    if not skip_experts:
                        m_exp = self.per_exp_re.match(dst_full)
                        if m_exp:
                            _, block_name, ei_s, wn = m_exp.groups()
                            ei = int(ei_s)
                            t = f.get_tensor(k).to(torch.bfloat16)
                            if wn in ("w1", "gate_proj"):
                                gu = sd[f"{block_name}.experts.gate_up_proj"]
                                gu[ei, : gu.shape[1] // 2].copy_(t)
                            elif wn in ("w3", "up_proj"):
                                gu = sd[f"{block_name}.experts.gate_up_proj"]
                                gu[ei, gu.shape[1] // 2 :].copy_(t)
                            else:
                                sd[f"{block_name}.experts.down_proj"][ei].copy_(t)
        return layer.to(dev)

    def release_layer(self, model: nn.Module, l_idx: int) -> None:
        model.model.layers[l_idx] = model.model.layers[l_idx].to_empty(device="meta")


def apply_layer_smoothquant(
    layer: nn.Module,
    mtype: str,
    spec: dict,
    alpha: float = 0.5,
    ratio_thresh: float = 8.0,
    max_thresh: float = 40.0,
) -> dict[str, torch.Tensor]:
    """Exact lossless SmoothQuant on outlier RMSNorms -> downstream weights (MoE v3, 0 extra bytes).

    Returns dict of modified non-quantized weights (`attr_path -> cpu tensor`) that must be saved
    into `block_{l:02d}.safetensors` and exported into the final checkpoint.
    """
    if alpha <= 0.0:
        return {}
    groups: list[tuple[str, list[str]]] = []
    if mtype == "gemma4_text":
        groups = [
            ("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
            ("pre_feedforward_layernorm", ["mlp.gate_proj", "mlp.up_proj"]),
            ("pre_feedforward_layernorm_2", ["experts.gate_up_proj"]),
        ]
    elif mtype == "flint":
        groups = [
            ("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
            (
                "post_attention_layernorm",
                [
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.gate",
                    "mlp.shared_expert.gate_proj",
                    "mlp.shared_expert.up_proj",
                    "mlp.experts.gate_up_proj",
                ],
            ),
        ]
    else:
        return {}

    modified: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for norm_path, targets in groups:
            norm_mod = _get_submod(layer, norm_path)
            if norm_mod is None or not hasattr(norm_mod, "weight"):
                continue
            w_n = norm_mod.weight.detach().float()
            w_abs = w_n.abs()
            med = max(float(w_abs.median().item()), 1e-4)
            mx = float(w_abs.max().item())
            if (mx / med) <= ratio_thresh and mx <= max_thresh:
                continue

            # Collect downstream parameters to scale along their input dimension (dim=-1)
            dst_params: list[tuple[str, nn.Parameter, bool]] = []
            for tpath in targets:
                if tpath.endswith(".gate_up_proj"):
                    parent = _get_submod(layer, tpath.rsplit(".", 1)[0])
                    if parent is not None and hasattr(parent, "gate_up_proj") and isinstance(parent.gate_up_proj, nn.Parameter):
                        if parent.gate_up_proj.shape[-1] == w_n.numel():
                            dst_params.append((tpath, parent.gate_up_proj, False))
                else:
                    sub = _get_submod(layer, tpath)
                    if sub is not None and hasattr(sub, "weight") and isinstance(sub.weight, nn.Parameter):
                        if sub.weight.shape[-1] == w_n.numel():
                            is_unquant = tpath.endswith(".gate")
                            dst_params.append((tpath + ".weight", sub.weight, is_unquant))
            if not dst_params:
                continue

            s = (w_abs.clamp_min(med) / med).pow(alpha).clamp(1.0, 16.0).to(norm_mod.weight.device)
            norm_mod.weight.data.copy_((w_n / s).to(norm_mod.weight.dtype))
            modified[f"{norm_path}.weight"] = norm_mod.weight.detach().cpu().clone()
            for pname, p, is_unquant in dst_params:
                p.data.copy_((p.data.float() * s).to(p.data.dtype))
                if is_unquant:
                    modified[pname] = p.detach().cpu().clone()
    return modified


def load_text_model_cpu(model_dir: Path, attn_impl: str, stream_layers: bool = False):
    """Load ONLY the text CausalLM on CPU in BF16 (or layer-streaming <4 GB CPU RAM when stream_layers=True)."""
    import transformers
    from transformers import AutoConfig

    mtype, spec = detect_arch_spec(model_dir)
    try:
        full_cfg = AutoConfig.from_pretrained(str(model_dir))
        text_cfg = getattr(full_cfg, "text_config", full_cfg)
    except (ValueError, KeyError):
        # Fallback for VL wrappers (e.g. minicpmv4_7) whose text_config is a standard model_type
        cfg_raw = json.loads((model_dir / "config.json").read_text())
        tc_dict = cfg_raw.get("text_config", cfg_raw)
        text_cfg = AutoConfig.for_model(**tc_dict)
    eff_attn = spec.get("attn_impl_override", attn_impl)
    text_cfg._attn_implementation = eff_attn

    cls = getattr(transformers, spec["cls_name"])
    # Instantiate meta model directly in BF16 so `to_empty(device="cpu")` avoids a 2x FP32 CPU RAM spike.
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            if spec.get("wrap_causal_lm"):
                model = _TextCausalLMWrapper(cls(text_cfg), text_cfg)
            else:
                model = cls(text_cfg)
        if stream_layers:
            # Materialize ONLY non-layer modules; keep all decoder layers on meta (<4 GB CPU RAM!)
            lm = model.model
            saved_layers = lm.layers
            lm.layers = nn.ModuleList()
            model = model.to_empty(device="cpu")
            lm.layers = saved_layers
        else:
            model = model.to_empty(device="cpu")
    finally:
        torch.set_default_dtype(old_dtype)
    # Restore FP32 non-persistent buffers (RoPE inv_freq, Gemma4 embed_scale)
    _reinit_non_persistent_buffers(model, text_cfg, mtype)

    if stream_layers:
        loader = LayerDiskLoader(model_dir, mtype, spec, text_cfg)
        loader.load_non_layer(model)
        if getattr(text_cfg, "tie_word_embeddings", False):
            model.lm_head.weight = model.model.embed_tokens.weight
        model._layer_loader = loader
        model.eval()
        _log(
            f"initialized {spec['cls_name']} in layer-streaming mode "
            f"({text_cfg.num_hidden_layers} layers on meta, <4 GB CPU RAM, attn={eff_attn})"
        )
        return model, text_cfg, mtype, spec

    model._layer_loader = None

    strip_pfx = spec["strip_prefix"]
    sd = model.state_dict()
    per_exp_re = re.compile(
        r"^model\.layers\.(\d+)\.(feed_forward|mlp)\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$"
    )

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text())["weight_map"]
        shards_to_keys: dict[str, list[str]] = {}
        for k, sf in wmap.items():
            if strip_pfx:
                if k.startswith(strip_pfx) or k.startswith("lm_head."):
                    shards_to_keys.setdefault(sf, []).append(k)
            else:
                shards_to_keys.setdefault(sf, []).append(k)
    else:
        shards_to_keys = {}
        for sf in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                ks = [
                    k
                    for k in f.keys()
                    if (not strip_pfx) or k.startswith(strip_pfx) or k.startswith("lm_head.")
                ]
                if ks:
                    shards_to_keys[sf.name] = ks

    loaded = 0
    loaded_keys: set[str] = set()
    for sf_name, keys in shards_to_keys.items():
        with safe_open(str(model_dir / sf_name), framework="pt", device="cpu") as f:
            for k in keys:
                dst_k = k.replace(strip_pfx, "model.", 1) if (strip_pfx and k.startswith(strip_pfx)) else k
                if mtype == "flint" and dst_k.endswith(".self_attn.softmax_offset"):
                    dst_k = dst_k[: -len("softmax_offset")] + "sinks"
                if dst_k in sd:
                    src_t = f.get_tensor(k)
                    # Preserve FP32 on persistent FP32 tensors like LFM2 expert_bias / Flint sinks
                    if src_t.dtype == torch.float32 and sd[dst_k].ndim == 1:
                        # Update buffer/param dtype in place on parent module
                        parts = dst_k.split(".")
                        parent = _get_submod(model, ".".join(parts[:-1]))
                        leaf = parts[-1]
                        if leaf in parent._buffers:
                            parent._buffers[leaf] = src_t.clone()
                        else:
                            sd[dst_k].copy_(src_t.to(sd[dst_k].dtype))
                    else:
                        sd[dst_k].copy_(src_t.to(sd[dst_k].dtype))
                    loaded += 1
                    loaded_keys.add(dst_k)
                    continue
                m_exp = per_exp_re.match(k)
                if m_exp:
                    li, block_name, ei, wn = int(m_exp.group(1)), m_exp.group(2), int(m_exp.group(3)), m_exp.group(4)
                    t = f.get_tensor(k).to(torch.bfloat16)
                    if wn in ("w1", "gate_proj"):
                        gu_k = f"model.layers.{li}.{block_name}.experts.gate_up_proj"
                        gu = sd[gu_k]
                        gu[ei, : gu.shape[1] // 2].copy_(t)
                        loaded_keys.add(gu_k)
                    elif wn in ("w3", "up_proj"):
                        gu_k = f"model.layers.{li}.{block_name}.experts.gate_up_proj"
                        gu = sd[gu_k]
                        gu[ei, gu.shape[1] // 2 :].copy_(t)
                        loaded_keys.add(gu_k)
                    else:
                        dn_k = f"model.layers.{li}.{block_name}.experts.down_proj"
                        sd[dn_k][ei].copy_(t)
                        loaded_keys.add(dn_k)
                    loaded += 1

    if getattr(text_cfg, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight
        loaded_keys.add("lm_head.weight")

    missing = [k for k in sd.keys() if k not in loaded_keys]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} weights during CPU load (e.g. {missing[:5]})")

    model.eval()
    _log(f"loaded {spec['cls_name']} on CPU ({loaded} tensors, {text_cfg.num_hidden_layers} layers, attn={eff_attn})")
    return model, text_cfg, mtype, spec


def build_corpus(tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    bos = tokenizer.bos_token_id
    chunk_need = seq_len if bos is not None else (seq_len + 1)

    def _pack(texts: Iterator[str], target: int, tag: str) -> list[list[int]]:
        seqs: list[list[int]] = []
        buf: list[int] = []
        eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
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
                    _log(f"corpus[{tag}]: {len(seqs)}/{target} seqs of {seq_len} tok (bos={bos})")
                    return seqs
        _log(f"corpus[{tag}]: {len(seqs)}/{target} seqs of {seq_len} tok (bos={bos})")
        return seqs

    n_wiki = int(n_seqs * 0.40)
    n_code = int(n_seqs * 0.25)
    n_math = int(n_seqs * 0.20)
    n_fr = (n_seqs - n_wiki - n_code - n_math) // 2
    n_es = n_seqs - n_wiki - n_code - n_math - n_fr

    all_seqs: list[list[int]] = []
    ds_w = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    all_seqs.extend(_pack((r["text"] for r in ds_w), n_wiki, "wikitext-103"))

    ds_c = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    all_seqs.extend(
        _pack(
            (f"### Instruction:\n{r.get('instruction', '')}\n### Code:\n{r.get('output', '')}" for r in ds_c),
            n_code,
            "code-python",
        )
    )

    ds_m = load_dataset("openai/gsm8k", "main", split="train")
    all_seqs.extend(_pack((f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_m), n_math, "gsm8k"))

    for lang, n_l in [("20231101.fr", n_fr), ("20231101.es", n_es)]:
        ds_l = load_dataset("wikimedia/wikipedia", lang, split="train", streaming=True)
        all_seqs.extend(_pack((r["text"] for r in ds_l), n_l, f"wiki-{lang[-2:]}"))

    perm = torch.randperm(len(all_seqs), generator=torch.Generator().manual_seed(123)).tolist()
    return torch.tensor([all_seqs[i] for i in perm[:n_seqs]], dtype=torch.int32)


# ---------------------------------------------------------------------------
# 5. Architecture-unified layer context (masks, RoPE, PLE, shared KV)
# ---------------------------------------------------------------------------


def prepare_layer_ctx(lm, mtype: str, seq_len: int, batch_size: int, device: torch.device) -> dict:
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )

    cfg = lm.config
    dummy = torch.empty((batch_size, seq_len, cfg.hidden_size), dtype=torch.bfloat16, device=device)

    if mtype == "gemma4_text":
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        mk = {"config": cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": pos_ids}
        masks = {
            "full_attention": create_causal_mask(**mk),
            "sliding_attention": create_sliding_window_causal_mask(**mk),
        }
        lm.rotary_emb.to(device)
        pos_embs = {lt: lm.rotary_emb(dummy, pos_ids, lt) for lt in lm.unique_layer_types}
        return {"pos_ids": pos_ids, "masks": masks, "pos_embs": pos_embs}

    if mtype in ("qwen3_5_text", "qwen3_5_moe_text"):
        text_pos = torch.arange(seq_len, device=device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
        pos_3d = text_pos.unsqueeze(0).expand(3, batch_size, -1)
        mk = {"config": cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": text_pos}
        masks = {
            "full_attention": create_causal_mask(**mk),
            "linear_attention": create_recurrent_attention_mask(**mk),
        }
        lm.rotary_emb.to(device)
        pos_embs = lm.rotary_emb(dummy, pos_3d)
        return {"pos_ids": text_pos, "masks": masks, "pos_embs": pos_embs}

    if mtype in ("muse_glimmer_text", "flint"):
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        mk = {"config": cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": pos_ids}
        masks = {
            "full_attention": create_causal_mask(**mk),
            "sliding_attention": create_sliding_window_causal_mask(**mk),
        }
        lm.rotary_emb.to(device)
        pos_embs = lm.rotary_emb(dummy, pos_ids)
        return {"pos_ids": pos_ids, "masks": masks, "pos_embs": pos_embs}

    if mtype == "flint":
        return layer(
            hb,
            attention_mask=m,
            position_ids=ctx["pos_ids"],
            past_key_values=None,
            use_cache=False,
            position_embeddings=ctx["pos_embs"],
        )
    if mtype == "lfm2_moe":
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        mk = {"config": cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": pos_ids}
        masks = {
            "full_attention": create_causal_mask(**mk),
            "conv": create_recurrent_attention_mask(**mk),
        }
        _, rot = _find_rotary_emb(lm)
        if rot is None:
            raise AttributeError(f"{type(lm).__name__} has no rotary embedding module (checked rotary_emb/pos_emb)")
        rot.to(device)
        pos_embs = rot(dummy, position_ids=pos_ids)
        return {"pos_ids": pos_ids, "masks": masks, "pos_embs": pos_embs}

    raise ValueError(mtype)


def call_decoder_layer(
    layer: nn.Module,
    mtype: str,
    cfg,
    l_idx: int,
    hb: torch.Tensor,
    ctx: dict,
    pli: torch.Tensor | None = None,
    skv: UserDict | None = None,
) -> torch.Tensor:
    bsz = hb.shape[0]
    lt = cfg.layer_types[l_idx]
    m = ctx["masks"][lt]
    if m is not None and m.shape[0] > bsz:
        m = m[:bsz]

    if mtype == "gemma4_text":
        return layer(
            hb,
            per_layer_input=pli,
            shared_kv_states=skv if skv is not None else UserDict(),
            position_embeddings=ctx["pos_embs"][lt],
            attention_mask=m,
            position_ids=ctx["pos_ids"],
            past_key_values=None,
        )
    if mtype in ("qwen3_5_text", "qwen3_5_moe_text"):
        pe0, pe1 = ctx["pos_embs"]
        pe = (pe0[:bsz] if pe0.shape[0] > bsz else pe0, pe1[:bsz] if pe1.shape[0] > bsz else pe1)
        p_ids = ctx["pos_ids"][:bsz] if ctx["pos_ids"].shape[0] > bsz else ctx["pos_ids"]
        return layer(
            hb,
            position_embeddings=pe,
            attention_mask=m,
            position_ids=p_ids,
            past_key_values=None,
            use_cache=False,
        )
    if mtype == "muse_glimmer_text":
        pe = ctx["pos_embs"] if cfg.layer_rope_theta[l_idx] else None
        return layer(
            hb,
            attention_mask=m,
            position_embeddings=pe,
            position_ids=ctx["pos_ids"],
            past_key_values=None,
        )
    if mtype == "flint":
        return layer(
            hb,
            attention_mask=m,
            position_ids=ctx["pos_ids"],
            past_key_values=None,
            use_cache=False,
            position_embeddings=ctx["pos_embs"],
        )
    if mtype == "lfm2_moe":
        return layer(
            hb,
            attention_mask=m,
            position_ids=ctx["pos_ids"],
            past_key_values=None,
            position_embeddings=ctx["pos_embs"],
        )
    raise ValueError(mtype)


def compute_initial_embeddings(lm, mtype: str, inp_ids: torch.Tensor, batch_size: int, dev: torch.device):
    cfg = lm.config
    N, T = inp_ids.shape
    has_ple = bool(mtype == "gemma4_text" and getattr(lm, "hidden_size_per_layer_input", 0))

    lm.embed_tokens.to(dev)
    if has_ple:
        lm.embed_tokens_per_layer.to(dev)
        lm.per_layer_model_projection.to(dev)
        lm.per_layer_projection_norm.to(dev)

    h_cpu = torch.empty((N, T, cfg.hidden_size), dtype=torch.bfloat16)
    ple_cpu = (
        torch.empty((N, T, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input), dtype=torch.bfloat16)
        if has_ple
        else None
    )
    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            ids_b = inp_ids[b0:b1].to(dev)
            emb_b = lm.embed_tokens(ids_b)
            h_cpu[b0:b1] = emb_b.cpu()
            if has_ple:
                pli = lm.get_per_layer_inputs(ids_b, emb_b)
                ple_cpu[b0:b1] = lm.project_per_layer_inputs(emb_b, pli).cpu()

    lm.embed_tokens.to("cpu")
    if has_ple:
        lm.embed_tokens_per_layer.to("cpu")
        lm.per_layer_model_projection.to("cpu")
        lm.per_layer_projection_norm.to("cpu")
    torch.cuda.empty_cache()
    return h_cpu, ple_cpu


# ---------------------------------------------------------------------------
# 6. Stage 1: Block-wise GSQ (dense) + Act-Order GPTQ (routed MoE experts) + RCO
# ---------------------------------------------------------------------------


def layer_dense_projs(layer: nn.Module, spec: dict) -> list[str]:
    out = []
    for projs in spec["fused_units"].values():
        for p in projs:
            if isinstance(_get_submod(layer, p), nn.Linear):
                out.append(p)
    return out


def run_stage1(
    model,
    mtype: str,
    spec: dict,
    model_dir: Path,
    work_dir: Path,
    n_calib: int,
    hessian_seqs: int,
    seq_len: int,
    batch_size: int,
    gsq_steps: int,
    gsq_lr: float,
    w4_group_size: int,
    w8_group_size: int,
    smooth_alpha: float = 0.0,
    dense_prec: str = "rco",
    intra_actorder: bool = False,
    cd_passes: int = 0,
    swiglu_w_balance: bool = False,
) -> tuple[list[dict], list[dict], set[tuple[int, str]], set[tuple[int, str]]]:
    from transformers import AutoTokenizer

    lm = model.model
    cfg = lm.config
    n_layers = int(cfg.num_hidden_layers)
    loader: LayerDiskLoader | None = getattr(model, "_layer_loader", None)

    # Instant resume when every Stage-1 block + metadata is already cached on disk
    if all(
        (work_dir / f"block_{l:02d}.safetensors").exists() and (work_dir / f"block_{l:02d}.json").exists()
        for l in range(n_layers)
    ):
        sens_records: list[dict] = []
        moe_records: list[dict] = []
        forced_w8_units: set[tuple[int, str]] = set()
        bf16_units: set[tuple[int, str]] = set()
        for l in range(n_layers):
            rec = json.loads((work_dir / f"block_{l:02d}.json").read_text())
            sens_records.extend(rec.get("sens", []))
            for u in rec.get("forced_w8_units", []):
                forced_w8_units.add((l, str(u)))
            for u in rec.get("bf16_units", []):
                bf16_units.add((l, str(u)))
            if "moe_w4_mse" in rec and rec["moe_w4_mse"] is not None:
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": float(rec["moe_w4_mse"]),
                        "moe_w4_rel_mse": float(rec.get("moe_w4_rel_mse", rec["moe_w4_mse"])),
                        "target_var": float(rec.get("target_var", 1.0)),
                    }
                )
        _log(f"reusing all {n_layers} cached Stage-1 blocks from {work_dir} (skipping Stage-1 forward)")
        return sens_records, moe_records, forced_w8_units, bf16_units

    dev = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    is_moe_model = bool(spec["experts_attr"])
    n_stage1_seqs = max(n_calib, hessian_seqs) if is_moe_model else n_calib
    seqs = build_corpus(tokenizer, n_stage1_seqs, seq_len)
    inp_ids = seqs[:, :seq_len].long()
    N_all, T = inp_ids.shape
    N = min(n_calib, N_all)
    if is_moe_model:
        _log(
            f"Stage-1 MoE v4 (dense_prec={dense_prec}): {N_all} seqs for static-group H-scale GPTQ + SwiGLU smooth, "
            f"{N} seqs for dense eval"
        )

    hidden_cpu, ple_cpu = compute_initial_embeddings(lm, mtype, inp_ids, batch_size, dev)
    ctx = prepare_layer_ctx(lm, mtype, T, batch_size, dev)

    kv_sources: set[int] = set()
    if mtype == "gemma4_text":
        for l in range(n_layers):
            attn = getattr(lm.layers[l], "self_attn", None)
            if attn is not None and getattr(attn, "store_full_length_kv", False):
                kv_sources.add(l)
    shared_kv_cpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _run_batch(layer: nn.Module, l_idx: int, hb: torch.Tensor, idx_slice):
        pli = ple_cpu[idx_slice, :, l_idx, :].to(dev) if ple_cpu is not None else None
        skv = UserDict()
        attn = getattr(layer, "self_attn", None)
        if attn is not None and getattr(attn, "is_kv_shared_layer", False):
            lt_key = attn.layer_type
            sk, sv = shared_kv_cpu[lt_key]
            skv[lt_key] = (sk[idx_slice].to(dev), sv[idx_slice].to(dev))
        out = call_decoder_layer(layer, mtype, cfg, l_idx, hb, ctx, pli=pli, skv=skv)
        return out, skv

    sens_records: list[dict] = []
    moe_records: list[dict] = []
    forced_w8_units: set[tuple[int, str]] = set()
    bf16_units: set[tuple[int, str]] = set()
    t_all = time.time()

    # Mandatory BF16 teacher sanity gate on a fixed clean English prompt before spending GPU time on Stage 1.
    # (Instruct-tuned models like gemma-4-31B-it can have CE > 10 on mid-article raw Wikipedia fragments even
    # when stock BF16 is 100% healthy, whereas clean English always gives CE ~ 0.8-2.5 and top1 > 55%.)
    sanity_flag = work_dir / "sanity_ok.txt"
    if not sanity_flag.exists():
        _log("running BF16 teacher sanity check across all layers...")
        t_san = time.time()
        san_txt = (
            "The quick brown fox jumps over the lazy dog. In mathematics, the Pythagorean theorem "
            "states that in a right triangle, the square of the hypotenuse equals the sum of the "
            "squares of the other two sides."
        )
        san_ids = tokenizer.encode(san_txt, add_special_tokens=False)
        if tokenizer.bos_token_id is not None and (not san_ids or san_ids[0] != tokenizer.bos_token_id):
            san_ids = [int(tokenizer.bos_token_id)] + san_ids
        san_inp = torch.tensor([san_ids[:-1]], dtype=torch.long)
        san_tgt = torch.tensor(san_ids[1:], dtype=torch.long, device=dev)
        T_san = int(san_inp.shape[1])
        h0_cpu, ple0_cpu = compute_initial_embeddings(lm, mtype, san_inp, 1, dev)
        h0 = h0_cpu.to(dev)
        ctx_san = prepare_layer_ctx(lm, mtype, T_san, 1, dev)
        skv_san = UserDict()
        with torch.no_grad():
            for ls in range(n_layers):
                lay = loader.materialize_layer(model, ls, dev) if loader is not None else lm.layers[ls].to(dev)
                pli_s = ple0_cpu[:, :, ls, :].to(dev) if ple0_cpu is not None else None
                h0 = call_decoder_layer(lay, mtype, cfg, ls, h0, ctx_san, pli=pli_s, skv=skv_san)
                if loader is not None:
                    loader.release_layer(model, ls)
                else:
                    lay.to("cpu")
            fn_mod = getattr(lm, spec["final_norm_attr"]).to(dev)
            lm_hw = model.lm_head.weight.detach().to(dev)
            h0 = fn_mod(h0)
            logits0 = _compute_logits(h0, lm_hw, cfg)
            ce0 = float(F.cross_entropy(logits0[0], san_tgt).item())
            top1_0 = float((logits0[0].argmax(dim=-1) == san_tgt).float().mean().item())
            fn_mod.to("cpu")
            del h0, h0_cpu, ple0_cpu, lm_hw, logits0, skv_san
        torch.cuda.empty_cache()
        ppl0 = math.exp(min(ce0, 50.0)) if math.isfinite(ce0) else float("inf")
        _log(
            f"BF16 teacher sanity check: CE={ce0:.4f}, PPL={ppl0:.2f}, top1={top1_0 * 100:.1f}% "
            f"({time.time() - t_san:.1f}s)"
        )
        if not math.isfinite(ce0) or ce0 > 8.5 or top1_0 < 0.35:
            raise RuntimeError(
                f"BF16 teacher sanity check FAILED: CE={ce0:.4f}, PPL={ppl0:.2f}, top1={top1_0 * 100:.1f}%"
            )
        sanity_flag.write_text(f"CE={ce0:.4f} PPL={ppl0:.2f} top1={top1_0:.4f}\n")

    for l in range(n_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        meta_file = work_dir / f"block_{l:02d}.json"
        layer = loader.materialize_layer(model, l, dev) if loader is not None else lm.layers[l].to(dev)

        # Apply exact lossless SmoothQuant BEFORE capturing Hessians & quantizing (mathematically identical BF16 output)
        smooth_saved: dict[str, torch.Tensor] = {}
        if not (blk_file.exists() and meta_file.exists()) and smooth_alpha > 0.0:
            smooth_saved = apply_layer_smoothquant(layer, mtype, spec, alpha=smooth_alpha)

        projs = layer_dense_projs(layer, spec)
        exp_mod = _get_submod(layer, spec["experts_attr"]) if spec["experts_attr"] else None
        has_experts = exp_mod is not None and hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")

        # Capture routed expert inputs & top-k routing on CPU during exact BF16 forward pass
        # (~1-2 GiB CPU RAM, 0 extra GPU VRAM) so v4 GPTQ can run SwiGLU smooth + quantized-gate_up H_dn.
        exp_xs_list: list[torch.Tensor] = []
        exp_ids_list: list[torch.Tensor] = []
        exp_hook = None
        if has_experts and not (blk_file.exists() and meta_file.exists()):
            def _capture_experts(_mod, args):
                hs, topk_idx = args[0], args[1]
                exp_xs_list.append(hs.detach().to(torch.bfloat16).cpu().reshape(-1, hs.shape[-1]))
                exp_ids_list.append(topk_idx.detach().to(torch.int32).cpu().reshape(-1, topk_idx.shape[-1]))

            exp_hook = exp_mod.register_forward_pre_hook(_capture_experts)

        # Compute exact BF16 layer outputs (across all N_all seqs so MoE experts get rich Hessians)
        target_out_cpu = torch.empty_like(hidden_cpu)
        kv_k_list, kv_v_list = [], []
        lt_store = layer.self_attn.layer_type if l in kv_sources else None
        with torch.no_grad():
            for b0 in range(0, N_all, batch_size):
                b1 = min(N_all, b0 + batch_size)
                ob, skv = _run_batch(layer, l, hidden_cpu[b0:b1].to(dev), slice(b0, b1))
                target_out_cpu[b0:b1] = ob.cpu()
                if lt_store is not None and lt_store in skv:
                    kv_k_list.append(skv[lt_store][0].cpu())
                    kv_v_list.append(skv[lt_store][1].cpu())
        if exp_hook is not None:
            exp_hook.remove()
        if lt_store is not None and kv_k_list:
            shared_kv_cpu[lt_store] = (torch.cat(kv_k_list, dim=0), torch.cat(kv_v_list, dim=0))

        if blk_file.exists() and meta_file.exists():
            rec = json.loads(meta_file.read_text())
            sens_records.extend(rec.get("sens", []))
            for u in rec.get("forced_w8_units", []):
                forced_w8_units.add((l, str(u)))
            for u in rec.get("bf16_units", []):
                bf16_units.add((l, str(u)))
            if "moe_w4_mse" in rec and rec["moe_w4_mse"] is not None:
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": float(rec["moe_w4_mse"]),
                        "moe_w4_rel_mse": float(rec.get("moe_w4_rel_mse", rec["moe_w4_mse"])),
                        "target_var": float(rec.get("target_var", 1.0)),
                    }
                )
            hidden_cpu = target_out_cpu
            if loader is not None:
                loader.release_layer(model, l)
            else:
                layer.to("cpu")
            torch.cuda.empty_cache()
            continue

        t0 = time.time()
        save_tensors: dict[str, torch.Tensor] = {}
        for sk, st in smooth_saved.items():
            save_tensors[f"smooth.{sk}"] = st

        n_eval = min(batch_size, N)
        target_var = max(float(target_out_cpu[:n_eval].float().var().item()), 1e-12)

        # A. Quantize routed MoE experts with v4 static-group dynamic H-scale GPTQ + SwiGLU smooth + quantized H_dn
        exp_info = ""
        if has_experts:
            E = int(exp_mod.num_experts)
            t_exp = time.time()
            xs_cpu_cat = torch.cat(exp_xs_list, dim=0)
            ids_cpu_cat = torch.cat(exp_ids_list, dim=0)
            exp_xs_list.clear()
            exp_ids_list.clear()
            gu_p, gu_s, dn_p, dn_s, exp_stats = quantize_moe_experts_v4(
                w13_all=exp_mod.gate_up_proj.detach(),
                w2_all=exp_mod.down_proj.detach(),
                act_fn=exp_mod.act_fn,
                xs_cpu=xs_cpu_cat,
                topk_ids_cpu=ids_cpu_cat,
                group_size=w4_group_size,
                dev=dev,
                damp=0.01,
                shrink_k=128.0,
                smooth=True,
                h_scale=True,
                intra_actorder=intra_actorder,
                cd_passes=cd_passes,
                swiglu_w_balance=swiglu_w_balance,
            )
            del xs_cpu_cat, ids_cpu_cat
            save_tensors["experts.gu_packed"] = gu_p
            save_tensors["experts.gu_scale"] = gu_s
            save_tensors["experts.dn_packed"] = dn_p
            save_tensors["experts.dn_scale"] = dn_s
            torch.cuda.empty_cache()
            exp_info = (
                f" | MoE v4-GPTQ {E}E min/med/max={exp_stats['min_tok']}/{exp_stats['med_tok']}/{exp_stats['max_tok']} "
                f"sq_a={exp_stats['smooth_alpha']:.2f} ({time.time() - t_exp:.1f}s)"
            )

        # B. Measure pure W4-expert layer output variance-normalized MSE (with exact BF16 dense weights)
        fast_exp = None
        moe_w4_mse: float | None = None
        moe_w4_rel_mse: float | None = None
        if has_experts and "experts.gu_packed" in save_tensors:
            fast_exp = FrozenPackedExpertsW4(
                num_experts=int(exp_mod.num_experts),
                act_fn=exp_mod.act_fn,
                gu_packed=save_tensors["experts.gu_packed"].to(dev),
                gu_scale=save_tensors["experts.gu_scale"].to(dev),
                dn_packed=save_tensors["experts.dn_packed"].to(dev),
                dn_scale=save_tensors["experts.dn_scale"].to(dev),
                group_size=w4_group_size,
            )
            _set_submod(layer, spec["experts_attr"], fast_exp)
            with torch.no_grad():
                ob_m, _ = _run_batch(layer, l, hidden_cpu[:n_eval].to(dev), slice(0, n_eval))
                moe_w4_mse = float(F.mse_loss(ob_m.float(), target_out_cpu[:n_eval].to(dev).float()).item())
                moe_w4_rel_mse = moe_w4_mse / target_var
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": moe_w4_mse,
                        "moe_w4_rel_mse": moe_w4_rel_mse,
                        "target_var": target_var,
                    }
                )
                exp_info += f" moe_rel={moe_w4_rel_mse:.6f}"

        orig_linears = {p: _get_submod(layer, p) for p in projs}
        blk_sens: list[dict] = []
        layer_forced_w8: list[str] = []
        layer_bf16_units: list[str] = []
        rtn_mse, gsq_mse, tag = 0.0, 0.0, dense_prec.upper()

        if dense_prec in ("w8", "bf16"):
            # Skip W4 GSQ on dense backbone: quantize all aligned fused units to W8A16-g128 (or keep BF16)
            with torch.no_grad():
                for unit_name, unit_projs in spec["fused_units"].items():
                    present = [p for p in unit_projs if p in orig_linears]
                    if not present:
                        continue
                    if dense_prec == "w8" and all(int(orig_linears[p].weight.shape[1]) % w8_group_size == 0 for p in present):
                        for p in present:
                            w_orig = orig_linears[p].weight.detach()
                            q8, s8 = quantize_rtn_sym(w_orig, num_bits=8, group_size=w8_group_size, mse_grid=False)
                            save_tensors[f"{p}.w8_packed"] = pack_sym_int_to_int32(q8, 8).cpu()
                            save_tensors[f"{p}.w8_scale"] = s8.cpu()
                        layer_forced_w8.append(unit_name)
                        forced_w8_units.add((l, unit_name))
                    else:
                        # Either dense_prec == "bf16", or an unaligned fused unit (K % w8_group_size != 0): keep exact BF16
                        layer_bf16_units.append(unit_name)
                        bf16_units.add((l, unit_name))
            tag = f"DENSE-{dense_prec.upper()}"
        else:
            gsq_mods = {p: GSQLinearW4(orig_linears[p], group_size=w4_group_size) for p in projs}
            for param in layer.parameters():
                param.requires_grad_(False)
            for p, gm in gsq_mods.items():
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
                    for b0 in range(0, N, batch_size):
                        b1 = min(N, b0 + batch_size)
                        ob, _ = _run_batch(layer, l, hidden_cpu[b0:b1].to(dev), slice(b0, b1))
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
                bidx = torch.randint(0, N, (batch_size,))
                opt.zero_grad(set_to_none=True)
                ob, _ = _run_batch(layer, l, hidden_cpu[bidx].to(dev), bidx)
                loss = F.mse_loss(ob.float(), target_out_cpu[bidx].to(dev).float())
                loss.backward()
                opt.step()
                sched.step()

            gsq_mse = _eval_block_mse(use_rtn=False)
            if not math.isfinite(rtn_mse):
                raise RuntimeError(f"Non-finite RTN MSE at layer {l}: rtn_mse={rtn_mse}")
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

                hb_s = hidden_cpu[:n_eval].to(dev)
                tb_s = target_out_cpu[:n_eval].to(dev)

                for unit_name, unit_projs in spec["fused_units"].items():
                    present = [p for p in unit_projs if p in orig_linears]
                    if not present or not all(p in w8_deq for p in present):
                        continue

                    def _eval_unit(w_map: dict[str, torch.Tensor]) -> float:
                        saved_w = {}
                        for p in present:
                            saved_w[p] = orig_linears[p].weight.data
                            orig_linears[p].weight.data = w_map[p]
                        ob, _ = _run_batch(layer, l, hb_s, slice(0, n_eval))
                        mse = F.mse_loss(ob.float(), tb_s.float()).item()
                        for p in present:
                            orig_linears[p].weight.data = saved_w[p]
                        return mse

                    err_w4 = _eval_unit(w4_deq)
                    err_w8 = _eval_unit(w8_deq)
                    u_w4_b = sum(w4_bytes[p] for p in present)
                    u_w8_b = sum(w8_bytes[p] for p in present)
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
                            "extra_bytes": u_w8_b - u_w4_b,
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
                    "smoothed": sorted(smooth_saved.keys()),
                    "sens": blk_sens,
                }
            )
        )
        sens_records.extend(blk_sens)
        sm_info = f" [SQ:{len(smooth_saved)}]" if smooth_saved else ""
        _log(
            f"layer {l:02d}/{n_layers} ({tag}) var={target_var:.3e}"
            + (f" rtn={rtn_mse:.6f} -> gsq={gsq_mse:.6f}" if dense_prec == "rco" else f" w8u={len(layer_forced_w8)} bf16u={len(layer_bf16_units)}")
            + f"{sm_info}{exp_info} [{time.time() - t0:.1f}s, total {time.time() - t_all:.0f}s]"
        )

        hidden_cpu = target_out_cpu
        if fast_exp is not None:
            _set_submod(layer, spec["experts_attr"], exp_mod)
            del fast_exp
        if loader is not None:
            loader.release_layer(model, l)
        else:
            layer.to("cpu")
        del orig_linears, save_tensors
        torch.cuda.empty_cache()

    return sens_records, moe_records, forced_w8_units, bf16_units


def select_w8_moe_layers(moe_records: list[dict], k_layers: int) -> set[int]:
    if k_layers <= 0 or not moe_records:
        return set()
    ranked = sorted(moe_records, key=lambda r: float(r.get("moe_w4_rel_mse", r["moe_w4_mse"])), reverse=True)
    return {int(r["layer"]) for r in ranked[:k_layers]}


def build_w8_moe_blocks(
    model,
    mtype: str,
    spec: dict,
    work_dir: Path,
    w8_moe_layers: set[int],
    smooth_alpha: float = 0.5,
) -> int:
    """Lazily quantize ONLY the selected top-K MoE layers' routed experts to W8A16-g128 (or g64 if I%128!=0)."""
    if not w8_moe_layers or not spec["experts_attr"]:
        return 128
    lm = model.model
    loader: LayerDiskLoader | None = getattr(model, "_layer_loader", None)
    dev = torch.device("cuda")
    moe_w8_gs = 128

    for l in sorted(w8_moe_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        bt = load_file(str(blk_file), device="cpu")
        if "experts.w8_gu_packed" in bt and "experts.w8_dn_packed" in bt:
            H_in = int(bt["experts.w8_gu_packed"].shape[2]) * 4
            moe_w8_gs = H_in // int(bt["experts.w8_gu_scale"].shape[2])
            continue

        layer = loader.materialize_layer(model, l, dev) if loader is not None else lm.layers[l].to(dev)
        if smooth_alpha > 0.0:
            apply_layer_smoothquant(layer, mtype, spec, alpha=smooth_alpha)
        exp_mod = _get_submod(layer, spec["experts_attr"])
        E = int(exp_mod.num_experts)
        H_dim = int(exp_mod.gate_up_proj.shape[-1])
        I_dim = int(exp_mod.down_proj.shape[-1])
        moe_w8_gs = 128 if (H_dim % 128 == 0 and I_dim % 128 == 0) else 64
        assert H_dim % moe_w8_gs == 0 and I_dim % moe_w8_gs == 0, f"H={H_dim}, I={I_dim} not divisible by {moe_w8_gs}"

        t0 = time.time()
        gu_p, gu_s, dn_p, dn_s = [], [], [], []
        with torch.no_grad():
            for ei in range(E):
                q_gu, s_gu = quantize_rtn_sym(exp_mod.gate_up_proj[ei], num_bits=8, group_size=moe_w8_gs, mse_grid=False)
                q_dn, s_dn = quantize_rtn_sym(exp_mod.down_proj[ei], num_bits=8, group_size=moe_w8_gs, mse_grid=False)
                gu_p.append(pack_sym_int_to_int32(q_gu, 8).cpu())
                gu_s.append(s_gu.cpu())
                dn_p.append(pack_sym_int_to_int32(q_dn, 8).cpu())
                dn_s.append(s_dn.cpu())
        bt["experts.w8_gu_packed"] = torch.stack(gu_p, dim=0)
        bt["experts.w8_gu_scale"] = torch.stack(gu_s, dim=0)
        bt["experts.w8_dn_packed"] = torch.stack(dn_p, dim=0)
        bt["experts.w8_dn_scale"] = torch.stack(dn_s, dim=0)
        save_file(bt, str(blk_file))
        _log(f"built W8A16-g{moe_w8_gs} RCO experts for MoE layer {l:02d} ({E}E, {time.time() - t0:.1f}s)")
        if loader is not None:
            loader.release_layer(model, l)
        else:
            layer.to("cpu")
        torch.cuda.empty_cache()
    return moe_w8_gs


def select_rco_units(sens_records: list[dict], w8_budget_frac: float) -> set[tuple[int, str]]:
    total_extra = sum(r["extra_bytes"] for r in sens_records)
    budget = int(total_extra * w8_budget_frac)
    ranked = sorted(
        sens_records, key=lambda r: float(r.get("rel_gain", r["gain"])) / max(1, r["extra_bytes"]), reverse=True
    )
    chosen: set[tuple[int, str]] = set()
    used = 0
    for r in ranked:
        if used + r["extra_bytes"] <= budget and float(r.get("rel_gain", r["gain"])) > 0:
            chosen.add((int(r["layer"]), str(r["unit"])))
            used += r["extra_bytes"]
    return chosen


def _clip_grad_norm_multidev(params: list[nn.Parameter], max_norm: float) -> None:
    """Vectorized global L2 gradient clipping across 1 or 2 GPUs (1 sync per device via _foreach_norm)."""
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


# ---------------------------------------------------------------------------
# 7. Stage 3: End-to-End Scale + RMSNorm KL-QAD (works for Dense AND MoE!)
# ---------------------------------------------------------------------------


def _compute_logits(h: torch.Tensor, lm_head_w: torch.Tensor, cfg) -> torch.Tensor:
    logits = F.linear(h, lm_head_w).float()
    out_mult = getattr(cfg, "output_multiplier", None)
    if out_mult is not None and float(out_mult) != 1.0:
        logits = logits * float(out_mult)
    softcap = getattr(cfg, "final_logit_softcapping", None)
    if softcap is not None and softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def run_stage3_kl_qad(
    model,
    mtype: str,
    spec: dict,
    model_dir: Path,
    work_dir: Path,
    w8_units: set[tuple[int, str]],
    w4_group_size: int,
    w8_group_size: int,
    kl_n_seqs: int,
    kl_steps: int,
    kl_lr: float,
    seq_len: int,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 128,
    scale_rank: int = 4,
    bf16_units: set[tuple[int, str]] | None = None,
    dense_prec: str = "rco",
    stage3_multi_gpu: str = "auto",
    kl_batch_size: int = 4,
    pipeline_overlap: bool = True,
    expert_scale_mode: str = "factorized",
    scale_wd: float = 1e-4,
    norm_lr_mult: float = 1.0,
    kl_warmup_steps: int = 0,
) -> None:
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoTokenizer

    lm = model.model
    cfg = lm.config
    n_layers = int(cfg.num_hidden_layers)
    dev = torch.device("cuda:0")
    final_norm = getattr(lm, spec["final_norm_attr"])
    loader: LayerDiskLoader | None = getattr(model, "_layer_loader", None)
    w8_moe_layers = w8_moe_layers or set()
    bf16_units = bf16_units or set()

    n_val = 16
    n_total = kl_n_seqs + n_val
    teacher_pt = work_dir / f"teacher_top64_{kl_n_seqs}_s{seq_len}.pt"
    if not teacher_pt.exists() and seq_len == 1024 and (work_dir / f"teacher_top64_{kl_n_seqs}.pt").exists():
        teacher_pt = work_dir / f"teacher_top64_{kl_n_seqs}.pt"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    if teacher_pt.exists():
        _log(f"reusing cached BF16 teacher logits {teacher_pt}")
        tdata = torch.load(teacher_pt, map_location="cpu", weights_only=True)
        seqs, top_ids, top_lp = tdata["seqs"], tdata["top_ids"], tdata["top_lp"]
    else:
        _log(f"caching BF16 teacher top-64 logits for {n_total} seqs of {seq_len} tok...")
        seqs = build_corpus(tokenizer, n_total, seq_len)
        inp_ids = seqs[:, :seq_len].long()
        t_bsz = 4 if seq_len >= 2048 else 8
        h_cpu, ple_cpu = compute_initial_embeddings(lm, mtype, inp_ids, t_bsz, dev)
        ctx_t = prepare_layer_ctx(lm, mtype, seq_len, t_bsz, dev)

        kv_sources = {
            l
            for l in range(n_layers)
            if mtype == "gemma4_text" and getattr(lm.layers[l].self_attn, "store_full_length_kv", False)
        }
        shared_kv_cpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        t0 = time.time()
        with torch.no_grad():
            for l in range(n_layers):
                layer = loader.materialize_layer(model, l, dev) if loader is not None else lm.layers[l].to(dev)
                kv_k_list, kv_v_list = [], []
                lt_store = layer.self_attn.layer_type if l in kv_sources else None
                for b0 in range(0, n_total, t_bsz):
                    b1 = min(n_total, b0 + t_bsz)
                    pli = ple_cpu[b0:b1, :, l, :].to(dev) if ple_cpu is not None else None
                    skv = UserDict()
                    if mtype == "gemma4_text" and getattr(layer.self_attn, "is_kv_shared_layer", False):
                        lt_key = layer.self_attn.layer_type
                        sk, sv = shared_kv_cpu[lt_key]
                        skv[lt_key] = (sk[b0:b1].to(dev), sv[b0:b1].to(dev))
                    h_cpu[b0:b1] = call_decoder_layer(layer, mtype, cfg, l, h_cpu[b0:b1].to(dev), ctx_t, pli, skv).cpu()
                    if lt_store is not None and lt_store in skv:
                        kv_k_list.append(skv[lt_store][0].cpu())
                        kv_v_list.append(skv[lt_store][1].cpu())
                if lt_store is not None and kv_k_list:
                    shared_kv_cpu[lt_store] = (torch.cat(kv_k_list, dim=0), torch.cat(kv_v_list, dim=0))
                if loader is not None:
                    loader.release_layer(model, l)
                else:
                    layer.to("cpu")
                if (l + 1) % 10 == 0 or l == n_layers - 1:
                    _log(f"  teacher layer {l + 1}/{n_layers} ({time.time() - t0:.0f}s)")

            final_norm.to(dev)
            lm_head_w = model.lm_head.weight.detach().to(dev)
            top_ids = torch.empty((n_total, seq_len, 64), dtype=torch.int32)
            top_lp = torch.empty((n_total, seq_len, 64), dtype=torch.float16)
            for b0 in range(0, n_total, 2):
                b1 = min(n_total, b0 + 2)
                hb = final_norm(h_cpu[b0:b1].to(dev))
                logits = _compute_logits(hb, lm_head_w, cfg)
                lp = F.log_softmax(logits, dim=-1)
                vals, inds = torch.topk(lp, 64, dim=-1)
                top_ids[b0:b1] = inds.to(torch.int32).cpu()
                top_lp[b0:b1] = vals.to(torch.float16).cpu()
            final_norm.to("cpu")
            del h_cpu, ple_cpu, shared_kv_cpu, lm_head_w
        torch.cuda.empty_cache()
        torch.save({"seqs": seqs, "top_ids": top_ids, "top_lp": top_lp}, teacher_pt)
        _log(f"cached teacher logits in {time.time() - t0:.0f}s")

    # Determine 1-GPU vs 2-GPU pipeline split for Stage 3
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_multi_gpu = (
        stage3_multi_gpu == "on"
        or (stage3_multi_gpu == "auto" and torch.cuda.device_count() >= 2 and gpu_gb < 48.0)
    ) and torch.cuda.device_count() >= 2
    if use_multi_gpu:
        split_l = max(1, min(n_layers - 1, n_layers // 2))
        layer_devs = [torch.device("cuda:0") if l < split_l else torch.device("cuda:1") for l in range(n_layers)]
        first_dev = torch.device("cuda:0")
        head_dev = torch.device("cuda:1")
        dev_str = f"2-GPU pipeline (L0..{split_l - 1}->cuda:0, L{split_l}..{n_layers - 1}+head->cuda:1)"
    else:
        layer_devs = [dev] * n_layers
        first_dev = dev
        head_dev = dev
        dev_str = "1-GPU (cuda:0)"

    # Install quantized student on GPU(s) (packed W4/W8/BF16 dense + packed W4/W8 MoE experts!)
    _log(
        f"installing quantized student for Stage-3 v4 KL-QAD ({dev_str}, dense={dense_prec}, "
        f"seq_len={seq_len}, scale_rank={scale_rank}, w8_moe={sorted(w8_moe_layers)})..."
    )
    for param in model.parameters():
        param.requires_grad_(False)

    embed_w_cpu = lm.embed_tokens.weight.detach().clone().cpu()
    if hasattr(lm.embed_tokens, "embed_norm"):
        lm.embed_tokens.embed_norm.to(first_dev)
    lm_head_w = model.lm_head.weight.detach().to(head_dev)
    has_ple = bool(mtype == "gemma4_text" and getattr(lm, "hidden_size_per_layer_input", 0))
    if has_ple:
        lm.embed_tokens_per_layer.to("cpu")
        lm.per_layer_model_projection.to(first_dev)
        lm.per_layer_projection_norm.to(first_dev)

    trainable: list[nn.Parameter] = []
    trainable_names: list[str] = []
    norm_hooks = []

    def _make_norm_trainable(mod: nn.Module, name: str) -> None:
        if hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.data = mod.weight.data.float()
            mod.weight.requires_grad_(True)
            trainable.append(mod.weight)
            trainable_names.append(name)
            # Guarantees BF16 output even on Lfm2MoeRMSNorm (which doesn't cast back internally)
            norm_hooks.append(mod.register_forward_hook(lambda _m, inp, out: out.to(inp[0].dtype)))

    # Cache unpacked int8 dense weights on >=60 GiB GPUs (e.g. A100 80 GB / G4 96 GB) for ~2.5x faster Stage 3
    cache_i8 = bool(gpu_gb >= 60.0 and not spec["experts_attr"])

    for l in range(n_layers):
        ldev = layer_devs[l]
        layer = (
            loader.materialize_layer(model, l, torch.device("cpu"), skip_experts=True)
            if loader is not None
            else lm.layers[l]
        )
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        # Restore exact SmoothQuant-modified non-quantized weights (norms + Flint mlp.gate)
        with torch.no_grad():
            for bk, bv in bt.items():
                if bk.startswith("smooth."):
                    rel = bk[len("smooth.") :]
                    parts = rel.split(".")
                    parent = _get_submod(layer, ".".join(parts[:-1]))
                    leaf = parts[-1]
                    if parent is not None and hasattr(parent, leaf):
                        p_obj = getattr(parent, leaf)
                        if isinstance(p_obj, nn.Parameter):
                            p_obj.data.copy_(bv.to(p_obj.dtype))

        for unit_name, unit_projs in spec["fused_units"].items():
            if (l, unit_name) in bf16_units:
                # Untouched frozen BF16 dense linear
                continue
            is_w8 = (l, unit_name) in w8_units
            nb = 8 if is_w8 else 4
            gs = w8_group_size if is_w8 else w4_group_size
            pfx = "w8" if is_w8 else "w4"
            for p in unit_projs:
                orig = _get_submod(layer, p)
                if not isinstance(orig, nn.Linear) or f"{p}.{pfx}_packed" not in bt:
                    continue
                bias = orig.bias.detach().to(ldev) if orig.bias is not None else None
                fmod = FrozenScaleCTLinear(
                    bt[f"{p}.{pfx}_packed"].to(ldev),
                    bt[f"{p}.{pfx}_scale"].to(ldev),
                    num_bits=nb,
                    group_size=gs,
                    bias=bias,
                    cache_int8=cache_i8,
                )
                _set_submod(layer, p, fmod)
                trainable.append(fmod.s_delta)
                trainable_names.append(f"L{l}.{p}.s_delta")

        if spec["experts_attr"] and "experts.gu_packed" in bt:
            orig_exp = _get_submod(layer, spec["experts_attr"])
            if orig_exp is not None:
                is_w8_moe = l in w8_moe_layers and "experts.w8_gu_packed" in bt
                e_nb = 8 if is_w8_moe else 4
                e_gs = moe_w8_group_size if is_w8_moe else w4_group_size
                e_pfx = "experts.w8_" if is_w8_moe else "experts."
                f_exp = FrozenPackedExpertsW4(
                    num_experts=int(orig_exp.num_experts),
                    act_fn=orig_exp.act_fn,
                    gu_packed=bt[f"{e_pfx}gu_packed"].to(ldev),
                    gu_scale=bt[f"{e_pfx}gu_scale"].to(ldev),
                    dn_packed=bt[f"{e_pfx}dn_packed"].to(ldev),
                    dn_scale=bt[f"{e_pfx}dn_scale"].to(ldev),
                    group_size=e_gs,
                    trainable_scales=True,
                    num_bits=e_nb,
                    scale_rank=scale_rank,
                    scale_mode=expert_scale_mode,
                )
                _set_submod(layer, spec["experts_attr"], f_exp)
                exp_attrs = (
                    ("gu_s_delta", "dn_s_delta")
                    if expert_scale_mode == "full"
                    else ("gu_d_row", "gu_d_col", "dn_d_row", "dn_d_col", "gu_u", "gu_v", "dn_u", "dn_v")
                )
                for p_attr in exp_attrs:
                    p_exp = getattr(f_exp, p_attr, None)
                    if p_exp is not None:
                        trainable.append(p_exp)
                        trainable_names.append(f"L{l}.experts.{p_attr}")

        layer.to(ldev)
        for mname, sub in layer.named_modules():
            if "norm" in mname.lower() and hasattr(sub, "weight") and isinstance(sub.weight, nn.Parameter):
                if sub.weight.ndim == 1:
                    _make_norm_trainable(sub, f"L{l}.{mname}.weight")

    final_norm.to(head_dev)
    _make_norm_trainable(final_norm, "final_norm.weight")
    gc.collect()
    for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()

    # Instant Stage-3 v4/v4.5 resume if already completed (or partial resume from last *BEST* step!)
    w8_tag = "_m" + "-".join(str(x) for x in sorted(w8_moe_layers)) if w8_moe_layers else ""
    sm_tag = f"_{expert_scale_mode}" if expert_scale_mode != "factorized" else ""
    stage3_ckpt = work_dir / f"stage3_kl_qad_v4_{dense_prec}_{kl_n_seqs}_s{seq_len}_r{scale_rank}{w8_tag}{sm_tag}_{kl_steps}.pt"
    start_step = 0
    if stage3_ckpt.exists():
        ck = torch.load(stage3_ckpt, map_location="cpu", weights_only=True)
        if set(ck.get("params", {}).keys()) == set(trainable_names):
            with torch.no_grad():
                for name, p in zip(trainable_names, trainable):
                    p.copy_(ck["params"][name].to(p.device, dtype=p.dtype))
            if ck.get("completed"):
                for hk in norm_hooks:
                    hk.remove()
                _log(
                    f"reused completed Stage-3 v4 KL-QAD checkpoint {stage3_ckpt} "
                    f"(best_kl={ck.get('best_kl', float('nan')):.5f})"
                )
                return
            start_step = int(ck.get("step", 0))
            _log(
                f"resuming partial Stage-3 v4 KL-QAD from step {start_step}/{kl_steps} "
                f"(saved best_kl={ck.get('best_kl', float('nan')):.5f})"
            )

    kv_sources = {
        j
        for j in range(n_layers)
        if mtype == "gemma4_text" and getattr(lm.layers[j].self_attn, "store_full_length_kv", False)
    }
    bs_kl = max(1, min(int(kl_batch_size), 8))
    grad_accum = max(1, 8 // bs_kl)
    ctx_by_dev = {d: prepare_layer_ctx(lm, mtype, seq_len, bs_kl, d) for d in set(layer_devs)}
    expert_specs: set[tuple[int, int]] = set()
    if spec["experts_attr"]:
        expert_specs.add((w4_group_size, 4))
        if w8_moe_layers:
            expert_specs.add((moe_w8_group_size, 8))
        _warmup_compiled_expert_ops(sorted(set(layer_devs), key=lambda d: d.index), expert_specs)
    use_1f1b = bool(use_multi_gpu and pipeline_overlap and grad_accum >= 2 and not kv_sources)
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

    def _compute_kl_from_h(h_out: torch.Tensor, ids_b: torch.Tensor, lp_b: torch.Tensor) -> tuple[torch.Tensor, float]:
        bsz_c = int(h_out.shape[0])
        h_norm = final_norm(h_out)
        kl_sum = None
        top1_sum = 0.0
        n_chunks = 0
        chunk_sz = max(64, 512 // max(1, bsz_c))
        for t0 in range(0, seq_len, chunk_sz):
            t1 = min(seq_len, t0 + chunk_sz)
            h_c = h_norm[:, t0:t1]
            ids_c = ids_b[:, t0:t1].long()
            p_log_c = lp_b[:, t0:t1]

            def _kl_chunk(h_in: torch.Tensor, _ids=ids_c, _plog=p_log_c) -> tuple[torch.Tensor, torch.Tensor]:
                logits = _compute_logits(h_in, lm_head_w, cfg)
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                q_log = logits.gather(-1, _ids) - lse
                p_log = _plog.float()
                # Exact truncated-top64 KL with explicit residual tail bin (eliminates over-sharpening)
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

    def _stage0_fwd(seq_cpu: torch.Tensor, grad: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        ids_in = seq_cpu[:, :seq_len].long()
        bsz_s = int(ids_in.shape[0])
        emb_raw = F.embedding(ids_in, embed_w_cpu).to(first_dev, non_blocking=True)
        if hasattr(lm.embed_tokens, "embed_norm"):
            h = lm.embed_tokens.embed_norm(emb_raw)
        else:
            embed_scale = getattr(lm.embed_tokens, "embed_scale", 1.0)
            h = (emb_raw.float() * float(embed_scale)).to(torch.bfloat16) if float(embed_scale) != 1.0 else emb_raw

        pli_all = None
        if has_ple:
            with torch.no_grad():
                pli_raw = F.embedding(ids_in, lm.embed_tokens_per_layer.weight).to(first_dev)
                pli_raw = pli_raw.reshape(bsz_s, seq_len, n_layers, cfg.hidden_size_per_layer_input)
                pli_raw = (pli_raw.float() * math.sqrt(cfg.hidden_size_per_layer_input)).to(torch.bfloat16)
                pli_all = lm.project_per_layer_inputs(h, pli_raw)

        skv0 = UserDict()
        ctx0 = ctx_by_dev[first_dev]
        for l in range(split_l):
            layer = lm.layers[l]
            pli = pli_all[:, :, l, :] if pli_all is not None else None

            def _run_l(h_in, _l=layer, _idx=l, _pli=pli):
                return call_decoder_layer(_l, mtype, cfg, _idx, h_in, ctx0, pli=_pli, skv=skv0)

            if grad and l not in kv_sources:
                h = checkpoint(_run_l, h, use_reentrant=False)
            else:
                h = _run_l(h)
        pli_s1 = pli_all[:, :, split_l:, :].detach() if pli_all is not None else None
        return h, pli_s1

    def _stage1_fwd_bwd(
        h1_in: torch.Tensor,
        pli_s1: torch.Tensor | None,
        ids_b: torch.Tensor,
        lp_b: torch.Tensor,
        loss_scale: float,
    ) -> tuple[torch.Tensor, float]:
        h_leaf = h1_in.detach().requires_grad_(True)
        h = h_leaf
        skv1 = UserDict()
        ctx1 = ctx_by_dev[head_dev]
        for l in range(split_l, n_layers):
            layer = lm.layers[l]
            pli = pli_s1[:, :, l - split_l, :] if pli_s1 is not None else None

            def _run_l(h_in, _l=layer, _idx=l, _pli=pli):
                return call_decoder_layer(_l, mtype, cfg, _idx, h_in, ctx1, pli=_pli, skv=skv1)

            h = checkpoint(_run_l, h, use_reentrant=False)
        kl, _ = _compute_kl_from_h(h, ids_b, lp_b)
        (kl / loss_scale).backward()
        return h_leaf.grad.detach(), float(kl.item())

    def _student_kl(seq_cpu: torch.Tensor, ids_b: torch.Tensor, lp_b: torch.Tensor, grad: bool):
        ids_in = seq_cpu[:, :seq_len].long()
        bsz_s = int(ids_in.shape[0])
        emb_raw = F.embedding(ids_in, embed_w_cpu).to(first_dev, non_blocking=True)
        if hasattr(lm.embed_tokens, "embed_norm"):
            h = lm.embed_tokens.embed_norm(emb_raw)
        else:
            embed_scale = getattr(lm.embed_tokens, "embed_scale", 1.0)
            h = (emb_raw.float() * float(embed_scale)).to(torch.bfloat16) if float(embed_scale) != 1.0 else emb_raw

        pli_all = None
        if has_ple:
            with torch.no_grad():
                pli_raw = F.embedding(ids_in, lm.embed_tokens_per_layer.weight).to(first_dev)
                pli_raw = pli_raw.reshape(bsz_s, seq_len, n_layers, cfg.hidden_size_per_layer_input)
                pli_raw = (pli_raw.float() * math.sqrt(cfg.hidden_size_per_layer_input)).to(torch.bfloat16)
                pli_all = lm.project_per_layer_inputs(h, pli_raw)

        skv = UserDict()
        for l in range(n_layers):
            layer = lm.layers[l]
            ldev = layer_devs[l]
            if h.device != ldev:
                h = h.to(ldev)
            pli = pli_all[:, :, l, :].to(ldev) if pli_all is not None else None
            if mtype == "gemma4_text" and getattr(layer.self_attn, "is_kv_shared_layer", False):
                lt_k = layer.self_attn.layer_type
                if lt_k in skv and skv[lt_k][0].device != ldev:
                    skv[lt_k] = (skv[lt_k][0].to(ldev), skv[lt_k][1].to(ldev))
            ctx_l = ctx_by_dev[ldev]

            def _run_l(h_in, _l=layer, _idx=l, _pli=pli, _ctx=ctx_l):
                return call_decoder_layer(_l, mtype, cfg, _idx, h_in, _ctx, pli=_pli, skv=skv)

            if grad and l not in kv_sources:
                h = checkpoint(_run_l, h, use_reentrant=False)
            else:
                h = _run_l(h)

        if h.device != head_dev:
            h = h.to(head_dev)
        return _compute_kl_from_h(h, ids_b, lp_b)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        kls, t1s = [], []
        n_v = max(1, n_total - kl_n_seqs)
        for i0 in range(kl_n_seqs, n_total, bs_kl):
            i1 = min(n_total, i0 + bs_kl)
            kl, t1 = _student_kl(seqs[i0:i1], top_ids[i0:i1].to(head_dev), top_lp[i0:i1].to(head_dev), grad=False)
            w_b = i1 - i0
            kls.append(kl.item() * w_b)
            t1s.append(t1 * w_b)
        return sum(kls) / n_v, sum(t1s) / n_v

    best_kl, pre_t1 = _eval_val()
    _log(f"pre-KL-QAD val: top64_tail_kl={best_kl:.5f}, top1={pre_t1 * 100:.2f}%")
    if not math.isfinite(best_kl):
        raise RuntimeError(f"Non-finite pre-KL-QAD validation KL: {best_kl}")
    def _snap_p(p: nn.Parameter, name: str) -> torch.Tensor:
        if expert_scale_mode == "full" and ".experts." in name:
            return p.detach().to(torch.float16).cpu().clone()
        return p.detach().cpu().clone()

    best_snap = {i: _snap_p(p, trainable_names[i]) for i, p in enumerate(trainable)}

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
            {"params": scale_params, "lr": kl_lr, "weight_decay": scale_wd},
            {"params": norm_params, "lr": kl_lr * norm_lr_mult, "weight_decay": 0.0},
        ],
        foreach=True,
    )
    warmup = max(0, min(int(kl_warmup_steps), max(0, kl_steps // 4)))

    def _lr_lambda(step_idx: int) -> float:
        if warmup > 0 and step_idx < warmup:
            return 0.1 + 0.9 * float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, kl_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    for _ in range(start_step):
        sched.step()

    pipe_pool = ThreadPoolExecutor(max_workers=2) if use_1f1b else None
    t_win = time.time()
    n_win = 0
    try:
        for step in range(start_step + 1, kl_steps + 1):
            opt.zero_grad(set_to_none=True)
            tr_kl = 0.0
            mb_idxs = [torch.randint(0, kl_n_seqs, (bs_kl,)).tolist() for _ in range(grad_accum)]
            if use_1f1b and pipe_pool is not None:
                # Exact 2-GPU 1F1B overlapped pipeline (GPU 0 owns L0..split_l-1, GPU 1 owns L_split..N-1+head)
                # All PCIe copies happen on main thread between barriers -> zero cross-device thread contention.
                h_mids: list[torch.Tensor | None] = [None] * grad_accum
                pli_s1s: list[torch.Tensor | None] = [None] * grad_accum
                g_mids: list[torch.Tensor | None] = [None] * grad_accum

                torch.cuda.set_device(first_dev)
                h_mids[0], pli_s1s[0] = _stage0_fwd(seqs[mb_idxs[0]], grad=True)
                torch.cuda.current_stream(first_dev).synchronize()

                for k in range(grad_accum):
                    h1_in = h_mids[k].detach().to(head_dev)
                    p1_in = pli_s1s[k].to(head_dev) if pli_s1s[k] is not None else None
                    pli_s1s[k] = None
                    ids_k = top_ids[mb_idxs[k]].to(head_dev)
                    lp_k = top_lp[mb_idxs[k]].to(head_dev)
                    torch.cuda.current_stream(head_dev).synchronize()

                    def _run_s1(_h1=h1_in, _p1=p1_in, _ids=ids_k, _lp=lp_k):
                        torch.cuda.set_device(head_dev)
                        g_d1, kl_v = _stage1_fwd_bwd(_h1, _p1, _ids, _lp, float(grad_accum))
                        torch.cuda.current_stream(head_dev).synchronize()
                        return g_d1, kl_v

                    def _run_s0(_k=k):
                        torch.cuda.set_device(first_dev)
                        if _k >= 1:
                            h0 = h_mids[_k - 1]
                            g0 = g_mids[_k - 1]
                            h_mids[_k - 1] = None
                            g_mids[_k - 1] = None
                            h0.backward(g0)
                            del h0, g0
                        if _k + 1 < grad_accum:
                            hn, pn = _stage0_fwd(seqs[mb_idxs[_k + 1]], grad=True)
                            h_mids[_k + 1] = hn
                            pli_s1s[_k + 1] = pn
                        torch.cuda.current_stream(first_dev).synchronize()

                    f1 = pipe_pool.submit(_run_s1)
                    f0 = pipe_pool.submit(_run_s0)
                    g_d1, kl_v = f1.result()
                    f0.result()
                    g_mids[k] = g_d1.to(first_dev)
                    del g_d1, h1_in, p1_in, ids_k, lp_k
                    torch.cuda.current_stream(first_dev).synchronize()
                    tr_kl += kl_v / grad_accum

                torch.cuda.set_device(first_dev)
                h_last = h_mids[grad_accum - 1]
                g_last = g_mids[grad_accum - 1]
                h_mids[grad_accum - 1] = None
                g_mids[grad_accum - 1] = None
                h_last.backward(g_last)
                del h_last, g_last
                torch.cuda.current_stream(first_dev).synchronize()
            else:
                for idxs in mb_idxs:
                    kl, _ = _student_kl(seqs[idxs], top_ids[idxs].to(head_dev), top_lp[idxs].to(head_dev), grad=True)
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
                    best_snap = {i: _snap_p(p, trainable_names[i]) for i, p in enumerate(trainable)}
                    torch.save(
                        {
                            "completed": False,
                            "step": step,
                            "best_kl": best_kl,
                            "params": {n: best_snap[i] for i, n in enumerate(trainable_names)},
                        },
                        stage3_ckpt,
                    )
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
            p.copy_(best_snap[i].to(device=p.device, dtype=p.dtype))
    torch.save(
        {
            "completed": True,
            "step": kl_steps,
            "best_kl": best_kl,
            "params": {n: best_snap[i] for i, n in enumerate(trainable_names)},
        },
        stage3_ckpt,
    )
    for hk in norm_hooks:
        hk.remove()


# ---------------------------------------------------------------------------
# 8. Universal Stock `compressed-tensors` Exporter (Dense + MoE)
# ---------------------------------------------------------------------------


def export_compressed_tensors_checkpoint(
    model_dir: Path,
    work_dir: Path,
    out_dir: Path,
    mtype: str,
    spec: dict,
    w8_units: set[tuple[int, str]],
    student_model,
    w4_group_size: int = 32,
    w8_group_size: int = 128,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 128,
    bf16_units: set[tuple[int, str]] | None = None,
    max_shard_bytes: int = 4_500_000_000,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    text_cfg = cfg_raw.get("text_config", cfg_raw)
    n_layers = int(text_cfg["num_hidden_layers"])
    lp = spec["layer_prefix"]
    exp_attr = spec["experts_attr"]
    g_name, u_name, d_name = spec["expert_key_names"]
    w8_moe_layers = w8_moe_layers or set()
    bf16_units = bf16_units or set()

    quant_replace: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    norm_replace: dict[str, torch.Tensor] = {}
    # For 3D fused experts on disk (Qwen3.6 / Gemma4-26B) or per-expert on disk (LFM2.5):
    # record keys to drop from source shards and stream quantized experts layer-by-layer from block files.
    expert_key_drop: set[str] = set()
    expert_layers: list[int] = []

    n_w4_dense, n_w8_dense, n_bf16_dense, n_w4_exp, n_w8_exp = 0, 0, 0, 0, 0
    for l in range(n_layers):
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        s_layer = student_model.model.layers[l] if student_model is not None else None

        # Always export SmoothQuant-modified non-quantized weights (norms + Flint mlp.gate)
        for bk, bv in bt.items():
            if bk.startswith("smooth."):
                rel = bk[len("smooth.") :]
                norm_replace[f"{lp}.{l}.{rel}"] = bv.clone().contiguous()

        for unit_name, unit_projs in spec["fused_units"].items():
            if (l, unit_name) in bf16_units:
                n_bf16_dense += len(unit_projs)
                continue
            is_w8 = (l, unit_name) in w8_units
            pfx = "w8" if is_w8 else "w4"
            pf = 4 if is_w8 else 8
            for p in unit_projs:
                if f"{p}.{pfx}_packed" not in bt:
                    continue
                orig_key = f"{lp}.{l}.{p}.weight"
                wp = bt[f"{p}.{pfx}_packed"].clone().contiguous()
                ws = (
                    _get_submod(s_layer, p).current_scale_bf16().cpu().clone().contiguous()
                    if s_layer is not None
                    else bt[f"{p}.{pfx}_scale"].to(torch.bfloat16).clone().contiguous()
                )
                wsh = torch.tensor([int(wp.shape[0]), int(wp.shape[1]) * pf], dtype=torch.int64)
                quant_replace[orig_key] = (wp, ws, wsh)
                if is_w8:
                    n_w8_dense += 1
                else:
                    n_w4_dense += 1

        if exp_attr and "experts.gu_packed" in bt:
            E = int(bt["experts.gu_packed"].shape[0])
            expert_key_drop.add(f"{lp}.{l}.{exp_attr}.gate_up_proj")
            expert_key_drop.add(f"{lp}.{l}.{exp_attr}.down_proj")
            for ei in range(E):
                for wn in (g_name, u_name, d_name):
                    expert_key_drop.add(f"{lp}.{l}.{exp_attr}.{ei}.{wn}.weight")
            expert_layers.append(l)
            if l in w8_moe_layers and "experts.w8_gu_packed" in bt:
                n_w8_exp += E
            else:
                n_w4_exp += E

        if s_layer is not None:
            for mname, sub in s_layer.named_modules():
                if "norm" in mname.lower() and hasattr(sub, "weight") and isinstance(sub.weight, nn.Parameter):
                    if sub.weight.ndim == 1:
                        norm_replace[f"{lp}.{l}.{mname}.weight"] = (
                            sub.weight.detach().to(torch.bfloat16).cpu().clone().contiguous()
                        )
        del bt

    if student_model is not None:
        fn = getattr(student_model.model, spec["final_norm_attr"])
        norm_replace[spec["final_norm_key"]] = fn.weight.detach().to(torch.bfloat16).cpu().clone().contiguous()

    # Stream source shards and emit sharded safetensors (~4.5 GB per shard)
    src_shards = sorted(model_dir.glob("*.safetensors"))
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 0
    weight_map: dict[str, str] = {}
    total_bytes = 0
    tmp_shards: list[Path] = []

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        if not cur_shard:
            return
        shard_idx += 1
        tmp_p = out_dir / f".tmp-shard-{shard_idx:05d}.safetensors"
        save_file(cur_shard, str(tmp_p), metadata={"format": "pt"})
        tmp_shards.append(tmp_p)
        for k in cur_shard:
            weight_map[k] = tmp_p.name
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
                elif k in norm_replace:
                    _add(k, norm_replace[k])
                else:
                    _add(k, f.get_tensor(k))

    # Stream packed routed experts layer-by-layer with independent storage per tensor
    # (safetensors forbids views/slices sharing an underlying storage within a shard).
    for l in expert_layers:
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        is_w8_moe = l in w8_moe_layers and "experts.w8_gu_packed" in bt
        e_pfx = "experts.w8_" if is_w8_moe else "experts."
        pf = 4 if is_w8_moe else 8
        gu_p = bt[f"{e_pfx}gu_packed"]  # [E, 2I, H//pf]
        gu_s = bt[f"{e_pfx}gu_scale"]   # [E, 2I, H//g]
        dn_p = bt[f"{e_pfx}dn_packed"]  # [E, H, I//pf]
        dn_s = bt[f"{e_pfx}dn_scale"]   # [E, H, I//g]
        if student_model is not None:
            s_exp = _get_submod(student_model.model.layers[l], exp_attr)
            if s_exp is not None and hasattr(s_exp, "current_scales_bf16"):
                gu_s_opt, dn_s_opt = s_exp.current_scales_bf16()
                gu_s = gu_s_opt.cpu()
                dn_s = dn_s_opt.cpu()
        E = int(gu_p.shape[0])
        half_i = int(gu_p.shape[1]) // 2
        H_in = int(gu_p.shape[2]) * pf
        H_out = int(dn_p.shape[1])
        I_in = int(dn_p.shape[2]) * pf
        for ei in range(E):
            base_e = f"{lp}.{l}.{exp_attr}.{ei}"
            _add(f"{base_e}.{g_name}.weight_packed", gu_p[ei, :half_i].clone().contiguous())
            _add(f"{base_e}.{g_name}.weight_scale", gu_s[ei, :half_i].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.{g_name}.weight_shape", torch.tensor([half_i, H_in], dtype=torch.int64))
            _add(f"{base_e}.{u_name}.weight_packed", gu_p[ei, half_i:].clone().contiguous())
            _add(f"{base_e}.{u_name}.weight_scale", gu_s[ei, half_i:].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.{u_name}.weight_shape", torch.tensor([half_i, H_in], dtype=torch.int64))
            _add(f"{base_e}.{d_name}.weight_packed", dn_p[ei].clone().contiguous())
            _add(f"{base_e}.{d_name}.weight_scale", dn_s[ei].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.{d_name}.weight_shape", torch.tensor([H_out, I_in], dtype=torch.int64))
        del bt
    _flush()

    n_shards = len(tmp_shards)
    rename_map: dict[str, str] = {}
    for i, tp in enumerate(tmp_shards, start=1):
        final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors" if n_shards > 1 else "model.safetensors"
        tp.rename(out_dir / final_name)
        rename_map[tp.name] = final_name
    weight_map = {k: rename_map[v] for k, v in weight_map.items()}

    if n_shards > 1:
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
        )

    cfg_raw["quantization_config"] = build_quantization_config(
        spec=spec,
        w8_units=w8_units,
        w4_group_size=w4_group_size,
        w8_group_size=w8_group_size,
        w8_moe_layers=w8_moe_layers,
        moe_w8_group_size=moe_w8_group_size,
        bf16_units=bf16_units,
    )
    (out_dir / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n")

    for item in model_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in (
            "config.json",
            "model.safetensors.index.json",
        ) and item.name.lower() != "readme.md":
            shutil.copy2(item, out_dir / item.name)

    _log(
        f"exported {out_dir}: {total_bytes / 1024**3:.2f} GiB across {n_shards} shard(s) "
        f"({n_w4_dense} W4-g{w4_group_size} + {n_w8_dense} W8-g{w8_group_size} + {n_bf16_dense} BF16 dense, "
        f"{n_w4_exp} W4 + {n_w8_exp} W8-g{moe_w8_group_size} experts)"
    )


# ---------------------------------------------------------------------------
# 9. Single-model & overnight queue runner
# ---------------------------------------------------------------------------


def run_one_model(model_dir: Path, work_dir: Path, out_dir: Path, args) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.force_stage1:
        removed = 0
        for pat in ("block_*.safetensors", "block_*.json", "stage3_kl_qad*.pt"):
            for fp in work_dir.glob(pat):
                fp.unlink()
                removed += 1
        _log(f"--force-stage1: cleared {removed} Stage-1/Stage-3 files in {work_dir} (preserving teacher logits)")

    model, text_cfg, mtype, spec = load_text_model_cpu(
        model_dir, attn_impl=args.attn_impl, stream_layers=args.stream_layers
    )
    is_moe_model = bool(spec["experts_attr"])
    dense_prec = args.moe_dense_precision
    if dense_prec == "auto":
        dense_prec = "w8" if is_moe_model else "rco"

    sens, moe_recs, forced_w8_units, bf16_units = run_stage1(
        model=model,
        mtype=mtype,
        spec=spec,
        model_dir=model_dir,
        work_dir=work_dir,
        n_calib=args.n_calib,
        hessian_seqs=args.hessian_seqs,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        gsq_steps=args.gsq_steps,
        gsq_lr=args.gsq_lr,
        w4_group_size=args.w4_group_size,
        w8_group_size=args.w8_group_size,
        smooth_alpha=args.smooth_alpha,
        dense_prec=dense_prec,
        intra_actorder=args.intra_actorder,
        cd_passes=args.cd_passes,
        swiglu_w_balance=args.swiglu_w_balance,
    )
    w8_units = forced_w8_units if dense_prec in ("w8", "bf16") else select_rco_units(sens, args.w8_budget_frac)
    w8_moe_layers = select_w8_moe_layers(moe_recs, args.moe_w8_layers)
    moe_w8_gs = build_w8_moe_blocks(
        model=model,
        mtype=mtype,
        spec=spec,
        work_dir=work_dir,
        w8_moe_layers=w8_moe_layers,
        smooth_alpha=args.smooth_alpha,
    )
    _log(
        f"RCO allocation (dense={dense_prec}): {len(w8_units)} W8A16-g{args.w8_group_size}, "
        f"{len(bf16_units)} BF16, {max(0, len(sens) - len(w8_units)) if dense_prec == 'rco' else 0} W4A16-g{args.w4_group_size} dense units | "
        f"MoE W8A16-g{moe_w8_gs} layers (variance-normalized): {sorted(w8_moe_layers)}"
    )

    kl_seq_len = args.kl_seq_len if args.kl_seq_len > 0 else args.seq_len
    student_for_export = None
    if not args.skip_kl:
        run_stage3_kl_qad(
            model=model,
            mtype=mtype,
            spec=spec,
            model_dir=model_dir,
            work_dir=work_dir,
            w8_units=w8_units,
            w4_group_size=args.w4_group_size,
            w8_group_size=args.w8_group_size,
            kl_n_seqs=args.kl_n_seqs,
            kl_steps=args.kl_steps,
            kl_lr=args.kl_lr,
            seq_len=kl_seq_len,
            w8_moe_layers=w8_moe_layers,
            moe_w8_group_size=moe_w8_gs,
            scale_rank=args.scale_rank,
            bf16_units=bf16_units,
            dense_prec=dense_prec,
            stage3_multi_gpu=args.stage3_multi_gpu,
            kl_batch_size=args.kl_batch_size,
            pipeline_overlap=not args.no_pipeline_overlap,
            expert_scale_mode=args.expert_scale_mode,
            scale_wd=args.scale_wd,
            norm_lr_mult=args.norm_lr_mult,
            kl_warmup_steps=args.kl_warmup_steps,
        )
        student_for_export = model

    export_compressed_tensors_checkpoint(
        model_dir=model_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        mtype=mtype,
        spec=spec,
        w8_units=w8_units,
        student_model=student_for_export,
        w4_group_size=args.w4_group_size,
        w8_group_size=args.w8_group_size,
        w8_moe_layers=w8_moe_layers,
        moe_w8_group_size=moe_w8_gs,
        bf16_units=bf16_units,
    )

    del model, student_for_export
    gc.collect()
    torch.cuda.empty_cache()


def run_queue(args) -> None:
    from huggingface_hub import snapshot_download

    drive_dir = Path(args.drive_dir)
    drive_dir.mkdir(parents=True, exist_ok=True)
    local_models = Path(args.local_cache) / "models"
    local_out = Path(args.local_cache) / "out"
    local_models.mkdir(parents=True, exist_ok=True)
    local_out.mkdir(parents=True, exist_ok=True)

    names = [x.strip() for x in args.queue.split(",") if x.strip()]
    for key in names:
        if key not in MODEL_QUEUE_PRESETS:
            raise ValueError(f"Unknown preset {key!r}; valid={list(MODEL_QUEUE_PRESETS)}")
        repo_id, out_name = MODEL_QUEUE_PRESETS[key]
        final_drive = drive_dir / out_name
        done_marker = final_drive / ".DONE"
        if done_marker.exists() and not (args.force_rerun or args.force_stage1):
            _log(f"=== SKIP {key} ({out_name} already completed on Drive; pass --force-rerun or --force-stage1 to redo) ===")
            continue

        _log(f"\n============================================================")
        _log(f"=== QUEUE START: {key} ({repo_id} -> {final_drive}) ===")
        _log(f"============================================================")
        t_start = time.time()
        src_dir = local_models / repo_id.split("/")[-1]
        out_dir = local_out / out_name
        work_dir = drive_dir / "work" / key

        try:
            _log(f"downloading {repo_id} -> {src_dir}...")
            snapshot_download(repo_id, local_dir=str(src_dir))
            if out_dir.exists():
                shutil.rmtree(out_dir)

            run_one_model(src_dir, work_dir, out_dir, args)

            _log(f"syncing {out_dir} -> {final_drive} ...")
            final_drive.mkdir(parents=True, exist_ok=True)
            if out_dir.resolve() != final_drive.resolve():
                if shutil.which("rsync"):
                    subprocess.run(["rsync", "-ah", "--info=progress2", f"{out_dir}/", f"{final_drive}/"], check=True)
                else:
                    shutil.copytree(out_dir, final_drive, dirs_exist_ok=True)
            done_marker.write_text(f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            _log(f"=== QUEUE DONE: {key} in {(time.time() - t_start) / 60:.1f} min ===")

            if not args.keep_work and work_dir.exists():
                shutil.rmtree(work_dir)
        except Exception as exc:
            _log(f"!!! QUEUE ERROR on {key}: {exc!r} (continuing to next model) !!!")
            import traceback

            traceback.print_exc()
        finally:
            if src_dir.exists():
                shutil.rmtree(src_dir, ignore_errors=True)
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Universal stock-vLLM compressed-tensors GSQ-RCO + GPTQ + KL-QAD")
    p.add_argument(
        "--queue",
        default=None,
        help="Comma-separated presets: bolt-e4b,gemma4-31b,muse-1.5-30b,qwen38-27b,qwen36-35b,gemma4-26b,lfm25-24b,minicpm-v-4.7,flint-1.1",
    )
    p.add_argument("--drive-dir", default="/content/drive/MyDrive/strix-quants")
    p.add_argument("--local-cache", default="/content/strix-tmp")
    p.add_argument("--keep-work", action="store_true", help="Keep per-layer work dirs on Drive after completion")
    p.add_argument("--force-rerun", action="store_true", help="Ignore .DONE marker in --queue and re-run Stage-3 v2 + export")
    p.add_argument(
        "--force-stage1",
        action="store_true",
        help="Clear cached Stage-1 blocks & Stage-3 ckpts (keeping teacher logits) to redo Shrinkage GPTQ + Stage-3 v2",
    )
    p.add_argument("--hessian-seqs", type=int, default=256, help="MoE Stage-1 Hessian sequence count (dense uses --n-calib)")
    p.add_argument("--model", default=None, help="Single local model dir (when not using --queue)")
    p.add_argument("--work-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--n-calib", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--gsq-steps", type=int, default=100)
    p.add_argument("--gsq-lr", type=float, default=0.05)
    p.add_argument("--w4-group-size", type=int, default=32)
    p.add_argument("--w8-group-size", type=int, default=128)
    p.add_argument("--w8-budget-frac", type=float, default=0.15)
    p.add_argument("--skip-kl", action="store_true")
    p.add_argument("--kl-n-seqs", type=int, default=192)
    p.add_argument("--kl-steps", type=int, default=100)
    p.add_argument("--kl-batch-size", type=int, default=4, help="Stage-3 KL-QAD micro-batch size (4 = 4x fewer expert dequants, exact eff_batch=8)")
    p.add_argument("--kl-lr", type=float, default=1e-4)
    p.add_argument("--no-pipeline-overlap", action="store_true", help="Disable 2-GPU 1F1B pipeline overlap in Stage-3")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile fused expert dequant/grad_m kernels")
    p.add_argument("--kl-seq-len", type=int, default=0, help="Stage-3 KL-QAD seq_len (0 = use --seq-len; 2048 recommended for MoE v3)")
    p.add_argument("--smooth-alpha", type=float, default=0.0, help="Optional SmoothQuant alpha on outlier RMSNorms (default 0.0; blind >0 hurts W4A16-g32 group scales)")
    p.add_argument("--moe-w8-layers", type=int, default=0, help="Promote top-K highest variance-normalized MSE MoE layers to W8A16-g128/g64 RCO")
    p.add_argument(
        "--moe-dense-precision",
        default="auto",
        choices=["auto", "w8", "bf16", "rco"],
        help="Dense backbone precision (auto = w8 for MoE models, rco for dense models)",
    )
    p.add_argument(
        "--stage3-multi-gpu",
        default="auto",
        choices=["auto", "on", "off"],
        help="2-GPU pipeline split in Stage-3 KL-QAD (auto = enabled when >=2 GPUs and GPU0 < 48 GiB)",
    )
    p.add_argument("--scale-rank", type=int, default=4, help="Low-rank expert scale adapter rank in Stage-3 KL-QAD (0 = rank-1 v2)")
    p.add_argument(
        "--expert-scale-mode",
        default="factorized",
        choices=["factorized", "full"],
        help="Stage-3 expert scale parameterization: factorized (d_row+d_col+UV) or full ([E,N,G] s_delta)",
    )
    p.add_argument("--scale-wd", type=float, default=1e-4, help="AdamW weight decay on scale deltas in Stage-3 (e.g. 1e-2 for full)")
    p.add_argument("--norm-lr-mult", type=float, default=1.0, help="RMSNorm LR multiplier relative to --kl-lr in Stage-3 (e.g. 0.3)")
    p.add_argument("--kl-warmup-steps", type=int, default=0, help="Linear warmup steps (0.1x -> 1.0x) before cosine decay in Stage-3")
    p.add_argument("--intra-actorder", action="store_true", help="Block-preserving group+intra-group Act-Order GPTQ (zero g_idx, Marlin safe)")
    p.add_argument("--cd-passes", type=int, default=0, help="Post-GPTQ blocked vectorized Hessian CD + exact full-H_gg BF16 scale refinement passes")
    p.add_argument("--swiglu-w-balance", action="store_true", help="Extend SwiGLU smoothing grid with weight-column-RMS balanced pairs")
    p.add_argument("--stream-layers", action="store_true", help="Stream BF16 decoder layers from disk (<4 GB CPU RAM for 50–80 GB models)")
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    args = p.parse_args()

    global _USE_TORCH_COMPILE_EXPERTS
    if args.no_compile:
        _USE_TORCH_COMPILE_EXPERTS = False

    props = torch.cuda.get_device_properties(0)
    _log(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GiB)")

    if args.queue:
        run_queue(args)
    else:
        assert args.model and args.work_dir and args.out, "Pass --queue OR (--model, --work-dir, --out)"
        run_one_model(Path(args.model), Path(args.work_dir), Path(args.out), args)


if __name__ == "__main__":
    main()
