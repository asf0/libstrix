# SPDX-License-Identifier: GPL-3.0-only
"""Strix-Halo-exclusive Hadamard-128 GSQ-RCO calibrator (Dense & MoE).

Produces standalone Strix-exclusive checkpoints with orthogonal 128-point
Walsh-Hadamard rotation (`hadamard128`) baked into weights so both GPU
(`lut16g32`/`w5g32`/`w8g128` + `moe_gemm_w4a16_lut16`/`moe_int8`) and XDNA2 NPU
prefill share the rotated activation space with zero extra rotation cost.

Supported modes:
  1. Dense (`gemma-4-31B-it`, `Qwen3.8-27B`):
     - Exports `strix_overlay_v1` safetensors (`hadamard128=True` on every
       `K % 128 == 0` fused vLLM linear + polished RMSNorms).
     - Supports `--mode mix` (3-tier concave-envelope RCO: `lut16g32` +
       `w5g32` + `w8g32`), `--mode w5` (`w5g32` + `w8g32`), and
       `--mode lut16` (`lut16g32` + `w8g32`).
     - Pass `--bake-out <dir>` to automatically bake a standalone checkpoint via
       `bake_strix_overlays.bake_dense_checkpoint`.
  2. MoE (`Qwen3.6-35B-A3B`, `MiniCPM-V-4.7-35B-A3B`):
     - Dense/NPU backbone: 100% `w8g32` (re-packed to `w8g128` at load) +
       `hadamard128=True`, baked into `strix_overlay.safetensors`.
     - Routed MoE experts (RCO): top `--moe-w8-layers` (default 3) by
       variance-normalized `mse / var(y)` in per-channel signed `int8` + `H128`
       (`StrixInt8Experts`), remaining layers in `W4A16-LUT16-g32 + H128`
       (`StrixTritonWNA16Experts`, exact `kLut16F32` Lloyd-Max codebook +
       256-seq Empirical Bayes Shrinkage GPTQ + Stage-3 factorized scale KL-QAD).

Engineered for local Dual AMD Radeon AI PRO R9700 (2x32 GiB `gfx1201`) with
`with torch.cuda.device(dev):` ROCm guards and 2-GPU 1F1B pipelined Stage 3.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from colab_mistral5_common import (  # noqa: E402
    GROUP_SIZE,
    LUT16_ORDERED_F32,
    dequant_lut16,
    dequant_w5g32,
    dequant_w8g32,
    pack_lut16_nibbles,
    pack_w5g32,
    pack_w8g32,
)
from colab_universal_ct_gsq_rco import (  # noqa: E402
    _clip_grad_norm_multidev,
    _compute_logits,
    _get_submod,
    _set_submod,
    build_corpus,
    call_decoder_layer,
    compute_initial_embeddings,
    detect_arch_spec,
    load_text_model_cpu,
    pack_sym_int_to_int32,
    prepare_layer_ctx,
)


def _load_or_build_tokens(
    model_dir: Path, n_seqs: int, seq_len: int, cache_path: Path
) -> torch.Tensor:
    if cache_path.is_file():
        toks = torch.load(cache_path, map_location="cpu", weights_only=True)
        if toks.shape[0] >= n_seqs and toks.shape[1] >= seq_len:
            _log(f"Loaded cached corpus tokens {tuple(toks.shape)} from {cache_path}")
            return toks[:n_seqs, :seq_len]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    toks = build_corpus(tok, n_seqs, seq_len)
    torch.save(toks, cache_path)
    return toks[:n_seqs, :seq_len]


def _log(msg: str) -> None:
    print(f"[strix-h128 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_warmup_cosine_sched(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 10,
    min_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup (0.1x -> 1.0x over first 10 steps) followed by cosine decay."""

    def _lr_lambda(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        w = min(warmup_steps, max(1, total_steps // 8))
        if step < w:
            return 0.1 + 0.9 * (step / float(w))
        prog = min(1.0, (step - w) / float(max(1, total_steps - w)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)


# Exact `kLut16F32` monotone codebook for MoE (`csrc/moe/w4_lut16.h`)
MOE_LUT16_F32: tuple[float, ...] = (
    -1.0,
    -0.7578125,
    -0.58984375,
    -0.453125,
    -0.3359375,
    -0.2314453125,
    -0.1328125,
    -0.04345703125,
    0.04345703125,
    0.1328125,
    0.2314453125,
    0.3359375,
    0.453125,
    0.58984375,
    0.7578125,
    1.0,
)
CLIP_RATIOS_16: tuple[float, ...] = tuple(1.0 - 0.02 * i for i in range(16))


# ---------------------------------------------------------------------------
# Orthogonal FP32 Walsh-Hadamard-128 (cos = 1.0 vs csrc/moe/hadamard128.hip)

_H128_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_h128_f32(device: torch.device) -> torch.Tensor:
    h = _H128_CACHE.get(device)
    if h is None:
        h = torch.ones((1, 1), dtype=torch.float32, device=device)
        for _ in range(7):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = (h * (128.0**-0.5)).contiguous()
        _H128_CACHE[device] = h
    return h


def hadamard128_pt(x: torch.Tensor) -> torch.Tensor:
    """Block-128 orthogonal Walsh-Hadamard transform along last dim (`H^2 = I`)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    d = orig_shape[-1]
    assert d % 128 == 0, f"hadamard128 requires last dim % 128 == 0, got {d}"
    h = _get_h128_f32(x.device)
    y = torch.matmul(x.reshape(-1, 128).float(), h)
    return y.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Dense quantization primitives (lut16g32, w5g32, w8g32 + H128)


def quantize_w8g32_rtn(
    weight_bf16: torch.Tensor, hadamard128: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 group-32 RTN (optionally in H128 space)."""
    w_in = (
        hadamard128_pt(weight_bf16.float()).to(torch.bfloat16)
        if hadamard128
        else weight_bf16
    )
    n, k = w_in.shape
    g = k // GROUP_SIZE
    w = w_in.float().reshape(n, g, GROUP_SIZE)
    amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    s = (amax / 127.0).to(torch.bfloat16)
    q = torch.round(w / s.float()).clamp(-128, 127)
    return pack_w8g32(q.reshape(n, k)), s.squeeze(-1).contiguous()


class _EvalWrappedLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        hadamard128: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.bias = bias
        self.hadamard128 = hadamard128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        return F.linear(x, self.weight, self.bias)


class DenseGSQLinear(nn.Module):
    """Block-wise STE-GSQ onto exact `lut16g32` or `w5g32` (group=32, optional H128).

    Uses a single FP32 latent `z [N, K]` (matching `colab_muse_glimmer_gsq_rco.GSQLinear`)
    so 450M-param Gemma-4-31B / Qwen3.8-27B layers fit in ~10 GiB VRAM instead of ~32 GiB.
    """

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        mode: str,
        bias: torch.Tensor | None = None,
        hadamard128: bool = True,
    ) -> None:
        super().__init__()
        assert mode in ("lut16", "w5")
        self.mode = mode
        self.hadamard128 = hadamard128
        self.bias = bias
        w_src = (
            hadamard128_pt(weight_bf16.float()).to(torch.bfloat16).contiguous()
            if hadamard128
            else weight_bf16
        )
        n, k = w_src.shape
        assert k % GROUP_SIZE == 0
        self.n_out, self.k_in = n, k
        g = k // GROUP_SIZE
        w = w_src.float().reshape(n, g, GROUP_SIZE)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

        if mode == "lut16":
            cb = torch.tensor(LUT16_ORDERED_F32, dtype=torch.float32, device=w.device)
            best_s = amax
            best_err = torch.full_like(amax, float("inf"))
            for ratio in (1.0, 0.95, 0.90, 0.85, 0.80):
                s = amax * ratio
                wn = (w / s).clamp(-1.0, 1.0)
                idx = (wn.unsqueeze(-1) - cb).abs().argmin(dim=-1)
                err = (cb[idx] * s - w).pow(2).sum(dim=-1, keepdim=True)
                better = err < best_err
                best_s = torch.where(better, s, best_s)
                best_err = torch.where(better, err, best_err)
            s_init = best_s.squeeze(-1).to(torch.bfloat16).float().clamp_min(1e-7)
            self.register_buffer("codebook", cb)
            self.register_buffer("mids", 0.5 * (cb[:-1] + cb[1:]))
        else:
            best_s = amax
            best_err = torch.full_like(amax, float("inf"))
            for ratio in (1.0, 0.96, 0.92, 0.88, 0.84):
                s = amax * ratio
                q = torch.round(w / (s / 15.0)).clamp(-16, 15)
                err = (q * (s / 15.0) - w).pow(2).sum(dim=-1, keepdim=True)
                better = err < best_err
                best_s = torch.where(better, s, best_s)
                best_err = torch.where(better, err, best_err)
            s_init = (best_s / 15.0).squeeze(-1).to(torch.bfloat16).float().clamp_min(1e-7)
            self.register_buffer("codebook", torch.empty(0, dtype=torch.float32, device=w.device))
            self.register_buffer("mids", torch.empty(0, dtype=torch.float32, device=w.device))

        z0 = (w / s_init.unsqueeze(-1)).reshape(n, k)
        self.register_buffer("z_init", z0.clone())
        self.register_buffer("s_init", s_init)
        self.z = nn.Parameter(z0)
        self.s_delta = nn.Parameter(torch.zeros_like(s_init))
        self.tau = 1.0
        self.hard = False

    def _effective_scale(self) -> torch.Tensor:
        return self.s_init * (1.0 + self.s_delta.clamp(-0.35, 0.35))

    def effective_weight(self) -> torch.Tensor:
        s_eff = self._effective_scale()
        s_bf = s_eff.to(torch.bfloat16).float()
        s_ste = s_eff + (s_bf - s_eff).detach()
        zg = self.z.view(self.n_out, self.k_in // GROUP_SIZE, GROUP_SIZE)
        if self.mode == "lut16":
            idx = torch.bucketize(zg.clamp(-1.0, 1.0), self.mids)
            q_val = self.codebook[idx]
        else:
            q_val = torch.round(zg).clamp(-16.0, 15.0)
        q_ste = zg + (q_val - zg).detach()
        return (q_ste * s_ste.unsqueeze(-1)).view(self.n_out, self.k_in).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        return F.linear(x, self.effective_weight(), self.bias)

    @torch.no_grad()
    def export_packed(self, rtn: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        z_use = self.z_init if rtn else self.z
        s_use = self.s_init if rtn else self._effective_scale()
        zg = z_use.view(self.n_out, self.k_in // GROUP_SIZE, GROUP_SIZE)
        if self.mode == "lut16":
            idx = torch.bucketize(zg.clamp(-1.0, 1.0), self.mids)
            w_p = pack_lut16_nibbles(idx.reshape(self.n_out, -1))
        else:
            q = torch.round(zg).clamp(-16, 15).to(torch.int16)
            w_p = pack_w5g32(q.reshape(self.n_out, -1))
        return w_p, s_use.to(torch.bfloat16).contiguous()


class FrozenOverlayScaleLinear(nn.Module):
    """Stage-3 KL-QAD linear for frozen `lut16g32`, `w5g32`, or `w8g32` + H128."""

    def __init__(
        self,
        fmt: str,
        w_u8: torch.Tensor,
        s_bf16: torch.Tensor,
        bias: torch.Tensor | None = None,
        hadamard128: bool = True,
    ) -> None:
        super().__init__()
        self.fmt = fmt
        self.hadamard128 = hadamard128
        self.bias = bias
        self.register_buffer("w_u8", w_u8)
        self.register_buffer("s_init", s_bf16.float().clone())
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))

    def _effective_scale(self) -> torch.Tensor:
        return self.s_init * (1.0 + self.s_delta.clamp(-0.5, 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        s_eff = self._effective_scale()
        s_bf = s_eff.to(torch.bfloat16)
        s_st = s_eff + (s_bf.float() - s_eff).detach()
        n, g = self.s_init.shape
        ones = torch.ones_like(s_bf)
        if self.fmt == "lut16g32":
            w_unit = dequant_lut16(self.w_u8, ones).float().reshape(n, g, GROUP_SIZE)
        elif self.fmt == "w5g32":
            w_unit = dequant_w5g32(self.w_u8, ones).float().reshape(n, g, GROUP_SIZE)
        else:
            w_unit = (self.w_u8.to(torch.int16) - 128).float().reshape(n, g, GROUP_SIZE)
        w = (w_unit * s_st.unsqueeze(-1)).reshape(n, -1).to(torch.bfloat16)
        return F.linear(x, w, self.bias)

    @torch.no_grad()
    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_u8.cpu(), self._effective_scale().to(torch.bfloat16).cpu().contiguous()


def _dequant_overlay_fmt(fmt: str, w_u8: torch.Tensor, s_bf16: torch.Tensor) -> torch.Tensor:
    if fmt == "lut16g32":
        return dequant_lut16(w_u8, s_bf16)
    if fmt == "w5g32":
        return dequant_w5g32(w_u8, s_bf16)
    return dequant_w8g32(w_u8, s_bf16)


# ---------------------------------------------------------------------------
# 3-Tier Concave-Envelope RCO Solver (lut16g32 / w5g32 / w8g32)


def solve_dense_rco_allocation(
    unit_stats: dict[str, dict[str, Any]],
    mode: str = "mix",
    w5_budget_frac: float = 0.25,
    w8_budget_frac: float = 0.15,
) -> dict[str, str]:
    """Allocate per-unit formats minimizing sum(rel_err) under exact byte budget.

    - `mode == "mix"`: 3-tier concave-envelope RCO over `{lut16g32, w5g32, w8g32}`.
      Total upgrade budget above all-`lut16g32` is
      `w5_budget_frac * sum(b_w5 - b_lut16) + w8_budget_frac * sum(b_w8 - b_lut16)`.
    - `mode == "w5"`: 2-tier RCO over `{w5g32, w8g32}` with `w8_budget_frac`.
    - `mode == "lut16"`: 2-tier RCO over `{lut16g32, w8g32}` with `w8_budget_frac`.
    """
    names = sorted(unit_stats.keys())
    if mode in ("w5", "lut16"):
        low_fmt = "w5g32" if mode == "w5" else "lut16g32"
        low_k = "w5" if mode == "w5" else "lut16"
        alloc = {n: low_fmt for n in names}
        extra_budget = w8_budget_frac * sum(
            unit_stats[n]["bytes_w8"] - unit_stats[n][f"bytes_{low_k}"] for n in names
        )
        scored = []
        for n in names:
            st = unit_stats[n]
            db = max(1, st["bytes_w8"] - st[f"bytes_{low_k}"])
            gain = max(0.0, st[f"rel_err_{low_k}"] - st["rel_err_w8"])
            scored.append((gain / db, db, n))
        scored.sort(reverse=True)
        used = 0.0
        for _, db, n in scored:
            if used + db <= extra_budget * 1.005:
                alloc[n] = "w8g32"
                used += db
        return alloc

    # 3-tier concave-envelope greedy Lagrangian RCO: lut16 -> w5 -> w8 (or direct lut16 -> w8)
    alloc = {n: "lut16g32" for n in names}
    extra_budget = (
        w5_budget_frac
        * sum(unit_stats[n]["bytes_w5"] - unit_stats[n]["bytes_lut16"] for n in names)
        + w8_budget_frac
        * sum(unit_stats[n]["bytes_w8"] - unit_stats[n]["bytes_lut16"] for n in names)
    )
    used = 0.0
    while True:
        best_ratio = 0.0
        best_move: tuple[str, str, int] | None = None
        for n in names:
            st = unit_stats[n]
            cur = alloc[n]
            if cur == "w8g32":
                continue
            cands = [("w5g32", "w5"), ("w8g32", "w8")] if cur == "lut16g32" else [("w8g32", "w8")]
            cur_k = "lut16" if cur == "lut16g32" else "w5"
            for nxt_fmt, nxt_k in cands:
                db = int(st[f"bytes_{nxt_k}"] - st[f"bytes_{cur_k}"])
                if db <= 0 or used + db > extra_budget * 1.005:
                    continue
                gain = float(st[f"rel_err_{cur_k}"] - st[f"rel_err_{nxt_k}"])
                if gain <= 0.0:
                    continue
                ratio = gain / db
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_move = (n, nxt_fmt, db)
        if best_move is None:
            break
        n, nxt_fmt, db = best_move
        alloc[n] = nxt_fmt
        used += db
    return alloc


# ---------------------------------------------------------------------------
# Exact vLLM fused module naming for Gemma-4 & Qwen3.5


def _vllm_unit_prefix(
    mtype: str, layer_idx: int, unit_name: str, present_projs: list[str]
) -> str:
    base = f"model.layers.{layer_idx}"
    if unit_name == "qkv":
        if mtype == "gemma4_text" and present_projs == ["self_attn.q_proj"]:
            return f"{base}.self_attn.q_proj"
        return f"{base}.self_attn.qkv_proj"
    if unit_name == "o_proj":
        return f"{base}.self_attn.o_proj"
    if unit_name == "in_proj_qkvz":
        return f"{base}.linear_attn.in_proj_qkvz"
    if unit_name == "gdn_out":
        return f"{base}.linear_attn.out_proj"
    if unit_name == "gate_up":
        return f"{base}.mlp.gate_up_proj"
    if unit_name == "down_proj":
        return f"{base}.mlp.down_proj"
    if unit_name in ("shared_gu", "shared_gate_up"):
        return f"{base}.mlp.shared_expert.gate_up_proj"
    if unit_name in ("shared_dn", "shared_down"):
        return f"{base}.mlp.shared_expert.down_proj"
    raise ValueError(f"unmapped unit {unit_name!r} for {mtype}")


def _fuse_unit_packed(
    mtype: str,
    unit_name: str,
    unit_projs: list[str],
    per_proj: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    is_gemma4_k_eq_v: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate packed `(w_u8, s_bf16)` along output dim 0 in exact vLLM shard order."""
    ws: list[torch.Tensor] = []
    ss: list[torch.Tensor] = []
    for p in unit_projs:
        if p in per_proj:
            w, s = per_proj[p]
            ws.append(w)
            ss.append(s)
    # Gemma-4 `attention_k_eq_v` full-attention layers omit `v_proj` in HF;
    # vLLM packs `[q_proj, k_proj, k_proj]` into `self_attn.qkv_proj`.
    if (
        mtype == "gemma4_text"
        and unit_name == "qkv"
        and is_gemma4_k_eq_v
        and "self_attn.v_proj" not in per_proj
        and "self_attn.k_proj" in per_proj
    ):
        wk, sk = per_proj["self_attn.k_proj"]
        ws.append(wk.clone())
        ss.append(sk.clone())
    assert ws, f"no projections found for unit {unit_name}"
    return torch.cat(ws, dim=0).contiguous(), torch.cat(ss, dim=0).contiguous()


def _gemma4_k_eq_v_layers(text_cfg: dict) -> set[int]:
    if not text_cfg.get("attention_k_eq_v", False):
        return set()
    n_layers = int(text_cfg["num_hidden_layers"])
    first_kv_shared = n_layers - int(text_cfg.get("num_kv_shared_layers", 0))
    layer_types = text_cfg.get("layer_types") or []
    return {
        i
        for i in range(min(first_kv_shared, len(layer_types)))
        if layer_types[i] == "full_attention"
    }


def _exact_tail_kl(logits: torch.Tensor, ti: torch.Tensor, tlp: torch.Tensor) -> torch.Tensor:
    """Exact 65-bin residual tail-KL with fp16-sum overshoot clamp."""
    log_q = F.log_softmax(logits, dim=-1)
    q_top = log_q.gather(-1, ti)
    p_top = tlp.exp()
    p_sum = p_top.sum(dim=-1)
    p_tail = (1.0 - p_sum).clamp_min(1e-7)
    q_sum = q_top.exp().sum(dim=-1)
    q_tail = (1.0 - q_sum).clamp_min(1e-7)
    kl_top = (p_top * (tlp - q_top)).sum(dim=-1)
    kl_tail = torch.where(
        p_sum < 1.0 - 1e-6,
        p_tail * (p_tail.log() - q_tail.log()),
        torch.zeros_like(p_tail),
    )
    return kl_top + kl_tail


# ---------------------------------------------------------------------------
# MoE Strix-Exclusive LUT16 + H128 GPTQ & Stage-3 Factorized Scale Experts


def _lut16_tables(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lut = torch.tensor(MOE_LUT16_F32, dtype=torch.float32, device=dev)
    mids = 0.5 * (lut[:-1] + lut[1:])
    return lut, mids


def _group_scale_lut16(
    w_grp: torch.Tensor,
    h_diag: torch.Tensor | None,
    lut: torch.Tensor,
    mids: torch.Tensor,
) -> torch.Tensor:
    """Clip search for `w_grp [E, N, G]` onto exact `MOE_LUT16_F32`."""
    amax = w_grp.abs().amax(dim=2, keepdim=True)
    wt = None
    if h_diag is not None:
        wt = torch.where(h_diag.sum(2, keepdim=True) > 0, h_diag, torch.ones_like(h_diag))
    best_s = amax.to(torch.bfloat16).float().clamp_min(1e-8)
    best_err: torch.Tensor | None = None
    for ratio in CLIP_RATIOS_16:
        s = (amax * ratio).to(torch.bfloat16).float()
        s_safe = torch.where(s > 0, s, torch.ones_like(s))
        idx = torch.bucketize(w_grp / s_safe, mids)
        q = lut[idx] * s
        err = (w_grp - q).square()
        if wt is not None:
            err = err * wt
        err = err.sum(2, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    return best_s


def _gptq_batched_lut16(
    w_in: torch.Tensor,
    h_in: torch.Tensor,
    group_size: int,
    damp: float = 0.01,
    per_expert_damp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched static-group GPTQ onto exact `MOE_LUT16_F32` (`q` in `-8..7`, `idx = q + 8`)."""
    e, n, k = w_in.shape
    ng = k // group_size
    dev = w_in.device
    lut, mids = _lut16_tables(dev)
    w = w_in.clone()
    h = h_in.clone()
    h_diag_raw = h.diagonal(dim1=1, dim2=2).clamp_min(0.0).clone()

    eye_idx = torch.arange(k, device=dev)
    dead = h[:, eye_idx, eye_idx] <= 0.0
    h[:, eye_idx, eye_idx] = torch.where(dead, torch.ones_like(h[:, eye_idx, eye_idx]), h[:, eye_idx, eye_idx])
    mean_d = h[:, eye_idx, eye_idx].mean(dim=1, keepdim=True).clamp_min(1e-6)
    d_fac = per_expert_damp if per_expert_damp is not None else damp
    h[:, eye_idx, eye_idx] += d_fac * mean_d

    # Per-expert 2D Cholesky on ROCm (`gfx1201` rocSOLVER rejects batched 3D Cholesky)
    if torch.version.hip is not None:
        hinv = torch.empty_like(h)
        eye_k = torch.eye(k, dtype=torch.float32, device=dev)
        for j in range(e):
            L = torch.linalg.cholesky(h[j])
            Linv = torch.linalg.solve_triangular(L, eye_k, upper=False)
            hinv[j] = Linv.t() @ Linv
    else:
        L = torch.linalg.cholesky(h)
        hinv = torch.cholesky_inverse(L)

    q_out = torch.empty((e, n, k), dtype=torch.int8, device=dev)
    s_out = torch.empty((e, n, ng), dtype=torch.bfloat16, device=dev)

    for g0 in range(0, k, group_size):
        g1 = g0 + group_size
        gi = g0 // group_size
        w_blk = w[:, :, g0:g1].clone()
        hinv_blk = hinv[:, g0:g1, g0:g1]
        s_g = _group_scale_lut16(w_blk, h_diag_raw[:, g0:g1].unsqueeze(1), lut, mids)
        s_safe = torch.where(s_g > 0, s_g, torch.ones_like(s_g))
        s_out[:, :, gi] = s_g.squeeze(2).to(torch.bfloat16)

        err_blk = torch.zeros_like(w_blk)
        for j in range(group_size):
            wj = w_blk[:, :, j]
            idx_j = torch.bucketize(wj / s_safe.squeeze(2), mids)
            qj = lut[idx_j] * s_g.squeeze(2)
            q_out[:, :, g0 + j] = (idx_j - 8).to(torch.int8)
            d_jj = hinv_blk[:, j, j].clamp_min(1e-8).unsqueeze(1)
            err_j = (wj - qj) / d_jj
            err_blk[:, :, j] = err_j
            if j + 1 < group_size:
                w_blk[:, :, j + 1 :] -= err_j.unsqueeze(2) * hinv_blk[:, j, j + 1 :].unsqueeze(1)
        if g1 < k:
            w[:, :, g1:] -= torch.bmm(err_blk, hinv[:, g0:g1, g1:])

    return q_out, s_out


def quantize_moe_experts_lut16_h128(
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    act_fn,
    xs_cpu: torch.Tensor,
    topk_ids_cpu: torch.Tensor,
    group_size: int,
    dev: torch.device,
    damp: float = 0.01,
    shrink_k: float = 128.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """H128-rotated 256-seq Empirical Bayes GPTQ onto exact `MOE_LUT16_F32`."""
    e_tot, n2i, h_dim = w13_all.shape
    i_dim = n2i // 2
    assert h_dim % 128 == 0 and i_dim % 128 == 0
    lut, _ = _lut16_tables(dev)

    flat = topk_ids_cpu.reshape(-1).long()
    valid = (flat >= 0) & (flat < e_tot)
    tok_all = torch.arange(topk_ids_cpu.size(0), dtype=torch.long).repeat_interleave(
        topk_ids_cpu.size(1)
    )
    flat_v = flat[valid]
    tok_v = tok_all[valid]
    order = torch.argsort(flat_v, stable=True)
    counts = torch.bincount(flat_v, minlength=e_tot)
    starts = torch.cumsum(counts, 0) - counts
    total_tokens = int(counts.sum().item())

    # Global mean H13 in H128-rotated input space
    h13_global = torch.zeros((h_dim, h_dim), dtype=torch.float32, device=dev)
    if total_tokens > 0:
        tok_mult = torch.bincount(tok_v, minlength=xs_cpu.size(0)).float()
        for t0 in range(0, xs_cpu.size(0), 16384):
            t1 = min(xs_cpu.size(0), t0 + 16384)
            m = tok_mult[t0:t1].to(dev)
            if float(m.sum().item()) == 0.0:
                continue
            xb = hadamard128_pt(xs_cpu[t0:t1].to(dev).float())
            h13_global.addmm_((xb * m.unsqueeze(1)).t(), xb)
        h13_global.div_(float(total_tokens))

    chunk_e = 64 if h_dim <= 2560 else 32
    gu_p_chunks, gu_s_chunks, dn_p_chunks, dn_s_chunks = [], [], [], []

    for e0 in range(0, e_tot, chunk_e):
        e1 = min(e_tot, e0 + chunk_e)
        ce = e1 - e0
        w13_rot = hadamard128_pt(w13_all[e0:e1].to(dev).float())
        w2_rot = hadamard128_pt(w2_all[e0:e1].to(dev).float())
        counts_c = counts[e0:e1]

        h13 = torch.zeros((ce, h_dim, h_dim), dtype=torch.float32, device=dev)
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
                xe = hadamard128_pt(xs_cpu.index_select(0, rows[r0:r1]).to(dev).float())
                h13[j].addmm_(xe.t(), xe)
            h13[j].div_(float(c))
            if shrink_k > 0.0 and total_tokens > 0:
                alpha = shrink_k / (float(c) + shrink_k)
                h13[j].mul_(1.0 - alpha).add_(h13_global, alpha=alpha)

        q13_c, s13_c = _gptq_batched_lut16(w13_rot, h13, group_size, damp=damp)
        del h13, w13_rot

        deq13_c = (
            lut[(q13_c.long() + 8)].view(ce, n2i, h_dim // group_size, group_size)
            * s13_c.float().unsqueeze(3)
        ).view(ce, n2i, h_dim)

        # Compute H_dn in H128-rotated intermediate space from quantized gate_up
        h2 = torch.zeros((ce, i_dim, i_dim), dtype=torch.float32, device=dev)
        for j in range(ce):
            ex = e0 + j
            c = int(counts[ex].item())
            if c == 0:
                continue
            rows = tok_v[order[starts[ex] : starts[ex] + c]]
            for r0 in range(0, c, 16384):
                r1 = min(c, r0 + 16384)
                xe = hadamard128_pt(xs_cpu.index_select(0, rows[r0:r1]).to(dev).float())
                gu_q = xe @ deq13_c[j].t()
                a_q = act_fn(gu_q[:, :i_dim]) * gu_q[:, i_dim:]
                a_rot = hadamard128_pt(a_q)
                h2[j].addmm_(a_rot.t(), a_rot)
            h2[j].div_(float(c))
        del deq13_c

        damp2 = None
        if shrink_k > 0.0:
            cf = counts_c.to(device=dev, dtype=torch.float32)
            damp2 = damp + 0.1 * (shrink_k / (cf + shrink_k))
            damp2 = torch.where(cf > 0, damp2, torch.full_like(damp2, damp)).unsqueeze(1)
        q2_c, s2_c = _gptq_batched_lut16(
            w2_rot, h2, group_size, damp=damp, per_expert_damp=damp2
        )
        del h2, w2_rot

        gu_p_chunks.append(pack_sym_int_to_int32(q13_c, 4).cpu())
        gu_s_chunks.append(s13_c.cpu())
        dn_p_chunks.append(pack_sym_int_to_int32(q2_c, 4).cpu())
        dn_s_chunks.append(s2_c.cpu())

    cnts_sorted = sorted(int(x) for x in counts.tolist())
    return (
        torch.cat(gu_p_chunks, dim=0),
        torch.cat(gu_s_chunks, dim=0),
        torch.cat(dn_p_chunks, dim=0),
        torch.cat(dn_s_chunks, dim=0),
        {"min_tok": cnts_sorted[0], "med_tok": cnts_sorted[e_tot // 2], "max_tok": cnts_sorted[-1]},
    )


def quantize_moe_experts_w8_channel_h128(
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel signed int8 + H128 matching `CompressedTensorsW8A8Int8MoEMethod`."""
    e_tot = w13_all.shape[0]
    q13_list, s13_list, q2_list, s2_list = [], [], [], []
    for e0 in range(0, e_tot, 64):
        e1 = min(e_tot, e0 + 64)
        for src, ql, sl in ((w13_all[e0:e1], q13_list, s13_list), (w2_all[e0:e1], q2_list, s2_list)):
            w = hadamard128_pt(src.to(dev).float())
            s = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            q = torch.round(w / s).clamp(-127, 127).to(torch.int8)
            ql.append(q.cpu())
            sl.append(s.to(torch.float32).cpu())
    return (
        torch.cat(q13_list, dim=0),
        torch.cat(s13_list, dim=0),
        torch.cat(q2_list, dim=0),
        torch.cat(s2_list, dim=0),
    )


def _unpack_moe_lut16_bf16(
    w_packed: torch.Tensor,
    s_bf16: torch.Tensor,
    group_size: int,
    lut_f32: torch.Tensor,
) -> torch.Tensor:
    """`[N, K/8]` int32 packed LUT16 + `[N, K/G]` bf16 -> `[N, K]` bf16."""
    n, kp = w_packed.shape
    p = w_packed.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=w_packed.device)
    idx = ((p.unsqueeze(-1) >> shifts) & 0xF).reshape(n, kp * 8)
    vals = lut_f32[idx]
    return (vals.reshape(n, -1, group_size) * s_bf16.float().unsqueeze(-1)).reshape(n, -1).to(
        torch.bfloat16
    )


class _FrozenMoELut16H128Fn(torch.autograd.Function):
    """O(1)-VRAM expert-by-expert analytical backward for H128 LUT16/W8 MoE + factorized scales."""

    @staticmethod
    def forward(
        ctx,
        x_rot: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        d_row13: torch.Tensor,
        d_col13: torch.Tensor,
        d_row2: torch.Tensor,
        d_col2: torch.Tensor,
        w13_q: torch.Tensor,
        s13_init: torch.Tensor,
        w2_q: torch.Tensor,
        s2_init: torch.Tensor,
        act_fn,
        group_size: int,
        is_w8: bool,
    ) -> torch.Tensor:
        dev = x_rot.device
        t_tot, h_dim = x_rot.shape
        top_k = topk_ids.shape[1]
        e_tot = w13_q.shape[0]
        i_dim = s13_init.shape[1] // 2
        lut = torch.tensor(MOE_LUT16_F32, dtype=torch.float32, device=dev)

        flat_e = topk_ids.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        tok_idx = torch.arange(t_tot, device=dev).repeat_interleave(top_k)
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=e_tot)
        starts = torch.cumsum(counts, 0) - counts
        counts_cpu = counts.tolist()
        starts_cpu = starts.tolist()

        out = torch.zeros((t_tot, h_dim), dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            for ex in range(e_tot):
                c = counts_cpu[ex]
                if c == 0:
                    continue
                pos = order[starts_cpu[ex] : starts_cpu[ex] + c]
                rows = tok_idx[pos]
                xe = x_rot.index_select(0, rows)
                if is_w8:
                    s13 = s13_init[ex] * (1.0 + d_row13[ex].clamp(-0.5, 0.5))
                    w13 = (w13_q[ex].float() * s13).to(torch.bfloat16)
                    s2 = s2_init[ex] * (1.0 + d_row2[ex].clamp(-0.5, 0.5))
                    w2 = (w2_q[ex].float() * s2).to(torch.bfloat16)
                else:
                    s13 = (
                        s13_init[ex]
                        * (1.0 + (d_row13[ex] + d_col13[ex]).clamp(-0.5, 0.5))
                    ).to(torch.bfloat16)
                    w13 = _unpack_moe_lut16_bf16(w13_q[ex], s13, group_size, lut)
                    s2 = (
                        s2_init[ex]
                        * (1.0 + (d_row2[ex] + d_col2[ex]).clamp(-0.5, 0.5))
                    ).to(torch.bfloat16)
                    w2 = _unpack_moe_lut16_bf16(w2_q[ex], s2, group_size, lut)
                gu = F.linear(xe, w13)
                act = act_fn(gu[:, :i_dim]) * gu[:, i_dim:]
                act_rot = hadamard128_pt(act)
                ye = F.linear(act_rot, w2)
                out.index_add_(0, rows, (ye * flat_w[pos].unsqueeze(1)).to(torch.bfloat16))

        ctx.save_for_backward(
            x_rot,
            topk_ids,
            topk_weights,
            d_row13,
            d_col13,
            d_row2,
            d_col2,
            w13_q,
            s13_init,
            w2_q,
            s2_init,
            order,
            tok_idx,
        )
        ctx.counts_cpu = counts_cpu
        ctx.starts_cpu = starts_cpu
        ctx.act_fn = act_fn
        ctx.group_size = group_size
        ctx.is_w8 = is_w8
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            x_rot,
            topk_ids,
            topk_weights,
            d_row13,
            d_col13,
            d_row2,
            d_col2,
            w13_q,
            s13_init,
            w2_q,
            s2_init,
            order,
            tok_idx,
        ) = ctx.saved_tensors
        dev = x_rot.device
        e_tot = w13_q.shape[0]
        i_dim = s13_init.shape[1] // 2
        lut = torch.tensor(MOE_LUT16_F32, dtype=torch.float32, device=dev)
        flat_w = topk_weights.reshape(-1)
        group_size = ctx.group_size
        is_w8 = ctx.is_w8

        grad_x = torch.zeros_like(x_rot)
        grad_w = torch.zeros_like(flat_w)
        g_dr13 = torch.zeros_like(d_row13)
        g_dc13 = torch.zeros_like(d_col13)
        g_dr2 = torch.zeros_like(d_row2)
        g_dc2 = torch.zeros_like(d_col2)

        for ex in range(e_tot):
            c = ctx.counts_cpu[ex]
            if c == 0:
                continue
            pos = order[ctx.starts_cpu[ex] : ctx.starts_cpu[ex] + c]
            rows = tok_idx[pos]
            xe = x_rot.index_select(0, rows)  # [c, H] bf16
            goe = grad_out.index_select(0, rows)  # [c, H] bf16
            we = flat_w[pos].unsqueeze(1)  # [c, 1] bf16
            g_ye = (goe * we).to(torch.bfloat16)  # [c, H]

            with torch.no_grad():
                if is_w8:
                    w13_u = w13_q[ex].float()  # [2I, H]
                    s13_eff = s13_init[ex] * (1.0 + d_row13[ex].clamp(-0.5, 0.5))
                    w13 = (w13_u * s13_eff).to(torch.bfloat16)
                    w2_u = w2_q[ex].float()  # [H, I]
                    s2_eff = s2_init[ex] * (1.0 + d_row2[ex].clamp(-0.5, 0.5))
                    w2 = (w2_u * s2_eff).to(torch.bfloat16)
                else:
                    w13_u = _unpack_moe_lut16_bf16(
                        w13_q[ex],
                        torch.ones_like(s13_init[ex], dtype=torch.bfloat16),
                        group_size,
                        lut,
                    ).float()
                    s13_delta = d_row13[ex] + d_col13[ex]
                    s13_eff = s13_init[ex] * (1.0 + s13_delta.clamp(-0.5, 0.5))
                    w13 = (
                        w13_u.view(w13_u.shape[0], -1, group_size)
                        * s13_eff.to(torch.bfloat16).float().unsqueeze(-1)
                    ).view_as(w13_u).to(torch.bfloat16)

                    w2_u = _unpack_moe_lut16_bf16(
                        w2_q[ex],
                        torch.ones_like(s2_init[ex], dtype=torch.bfloat16),
                        group_size,
                        lut,
                    ).float()
                    s2_delta = d_row2[ex] + d_col2[ex]
                    s2_eff = s2_init[ex] * (1.0 + s2_delta.clamp(-0.5, 0.5))
                    w2 = (
                        w2_u.view(w2_u.shape[0], -1, group_size)
                        * s2_eff.to(torch.bfloat16).float().unsqueeze(-1)
                    ).view_as(w2_u).to(torch.bfloat16)

                # Forward recompute
                gu = F.linear(xe, w13)  # [c, 2I]
                gate, up = gu[:, :i_dim], gu[:, i_dim:]
                gate_f = gate.float()
                sig_g = torch.sigmoid(gate_f)
                silu_g = gate_f * sig_g
                act = (silu_g * up.float()).to(torch.bfloat16)  # [c, I]
                act_rot = hadamard128_pt(act)  # [c, I]
                ye = F.linear(act_rot, w2)  # [c, H]

                # Router weight grad
                grad_w[pos] = (ye.float() * goe.float()).sum(dim=-1).to(grad_w.dtype)

                # Backward through w2
                g_act_rot = F.linear(g_ye, w2.t())  # [c, I]
                g_w2 = g_ye.float().t() @ act_rot.float()  # [H, I]
                if is_w8:
                    m2 = (d_row2[ex].abs() < 0.5).float()
                    g_dr2[ex] = (g_w2 * w2_u).sum(dim=-1, keepdim=True) * s2_init[ex] * m2
                else:
                    m2 = (s2_delta.abs() < 0.5).float()
                    g_s2 = (
                        (g_w2 * w2_u).view(w2_u.shape[0], -1, group_size).sum(dim=-1)
                        * s2_init[ex]
                        * m2
                    )
                    g_dr2[ex] = g_s2.sum(dim=-1, keepdim=True)
                    g_dc2[ex] = g_s2.sum(dim=0, keepdim=True)

                # Backward through hadamard128 (H^T = H) and SiLU-and-mul
                g_act = hadamard128_pt(g_act_rot).float()  # [c, I]
                dsilu = sig_g * (1.0 + gate_f * (1.0 - sig_g))
                g_gate = g_act * up.float() * dsilu
                g_up = g_act * silu_g
                g_gu = torch.cat([g_gate, g_up], dim=-1).to(torch.bfloat16)  # [c, 2I]

                # Backward through w13
                g_xe = F.linear(g_gu, w13.t())  # [c, H]
                grad_x.index_add_(0, rows, g_xe)
                g_w13 = g_gu.float().t() @ xe.float()  # [2I, H]
                if is_w8:
                    m13 = (d_row13[ex].abs() < 0.5).float()
                    g_dr13[ex] = (g_w13 * w13_u).sum(dim=-1, keepdim=True) * s13_init[ex] * m13
                else:
                    m13 = (s13_delta.abs() < 0.5).float()
                    g_s13 = (
                        (g_w13 * w13_u).view(w13_u.shape[0], -1, group_size).sum(dim=-1)
                        * s13_init[ex]
                        * m13
                    )
                    g_dr13[ex] = g_s13.sum(dim=-1, keepdim=True)
                    g_dc13[ex] = g_s13.sum(dim=0, keepdim=True)

        return (
            grad_x,
            None,
            grad_w.view_as(topk_weights),
            g_dr13,
            g_dc13,
            g_dr2,
            g_dc2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FrozenStrixH128MoEExperts(nn.Module):
    """Drop-in replacement for Qwen3.5 MoE `experts` with H128 LUT16 or W8 + trainable scales."""

    def __init__(
        self,
        w13_q: torch.Tensor,
        s13: torch.Tensor,
        w2_q: torch.Tensor,
        s2: torch.Tensor,
        act_fn,
        group_size: int = 32,
        is_w8: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("w13_q", w13_q)
        self.register_buffer("s13_init", s13.float().clone())
        self.register_buffer("w2_q", w2_q)
        self.register_buffer("s2_init", s2.float().clone())
        self.act_fn = act_fn
        self.group_size = group_size
        self.is_w8 = is_w8

        e, n13, g13 = self.s13_init.shape
        _, n2, g2 = self.s2_init.shape
        self.d_row13 = nn.Parameter(torch.zeros((e, n13, 1), dtype=torch.float32, device=w13_q.device))
        self.d_col13 = nn.Parameter(torch.zeros((e, 1, g13), dtype=torch.float32, device=w13_q.device))
        self.d_row2 = nn.Parameter(torch.zeros((e, n2, 1), dtype=torch.float32, device=w13_q.device))
        self.d_col2 = nn.Parameter(torch.zeros((e, 1, g2), dtype=torch.float32, device=w13_q.device))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        x_rot = hadamard128_pt(hidden_states.to(torch.bfloat16))
        return _FrozenMoELut16H128Fn.apply(
            x_rot,
            top_k_index,
            top_k_weights,
            self.d_row13,
            self.d_col13,
            self.d_row2,
            self.d_col2,
            self.w13_q,
            self.s13_init,
            self.w2_q,
            self.s2_init,
            self.act_fn,
            self.group_size,
            self.is_w8,
        )

    @torch.no_grad()
    def export_scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_w8:
            s13 = (self.s13_init * (1.0 + self.d_row13.clamp(-0.5, 0.5))).to(torch.float32).cpu()
            s2 = (self.s2_init * (1.0 + self.d_row2.clamp(-0.5, 0.5))).to(torch.float32).cpu()
            return s13, s2
        s13 = (
            self.s13_init * (1.0 + (self.d_row13 + self.d_col13).clamp(-0.5, 0.5))
        ).to(torch.bfloat16).cpu()
        s2 = (
            self.s2_init * (1.0 + (self.d_row2 + self.d_col2).clamp(-0.5, 0.5))
        ).to(torch.bfloat16).cpu()
        return s13, s2


# ---------------------------------------------------------------------------
# Dense Strix-Exclusive Pipeline (Gemma-4-31B, Qwen3.8-27B)


def _is_moe_checkpoint(model_dir: Path, spec: dict) -> bool:
    if spec["experts_attr"] is None:
        return False
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    tc = cfg_raw.get("text_config", cfg_raw)
    if tc.get("enable_moe_block") is False:
        return False
    if "num_experts" in tc and not tc.get("num_experts"):
        return False
    return True


def run_dense_strix_pipeline(args: argparse.Namespace) -> None:
    model_dir = Path(args.model)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    dev0 = torch.device("cuda:0")

    model_cpu, text_cfg_obj, mtype, spec = load_text_model_cpu(
        model_dir, attn_impl="sdpa", stream_layers=True
    )
    assert not _is_moe_checkpoint(model_dir, spec), (
        f"Dense pipeline expects dense architecture, got MoE {mtype} (use --arch-kind moe)"
    )
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    text_cfg = cfg_raw.get("text_config", cfg_raw)
    k_eq_v_layers = _gemma4_k_eq_v_layers(text_cfg) if mtype == "gemma4_text" else set()
    had128 = not args.no_hadamard128
    modes_to_cal = ["lut16", "w5"] if args.mode == "mix" else [args.mode]

    _log(
        f"Dense Strix-H128 pipeline: model={model_dir.name} ({mtype}), "
        f"mode={args.mode}, hadamard128={had128}"
    )

    n_layers = len(model_cpu.model.layers)
    disk = model_cpu._layer_loader

    n_tok = max(args.n_calib, args.kl_n_seqs)
    tokens_all = _load_or_build_tokens(
        model_dir, n_tok, args.seq_len, work_dir / f"tokens_n{n_tok}_l{args.seq_len}.pt"
    )
    s1_tokens = tokens_all[: args.n_calib]

    stats_path = work_dir / "dense_stats.json"
    all_stats: dict[str, dict] = json.loads(stats_path.read_text()) if stats_path.is_file() else {}

    def _pli_slice(ple_cpu: torch.Tensor | None, idxs, li: int, dev: torch.device):
        if ple_cpu is None:
            return None
        return ple_cpu[idxs, :, li, :].to(dev)

    # ---------------- Stage 1: Layer-by-layer GSQ + Sensitivity ----------------
    all_blocks_done = all(
        (work_dir / f"block_{li:02d}.safetensors").is_file() and f"layer_{li:02d}" in all_stats
        for li in range(n_layers)
    )
    if all_blocks_done and not args.kl_only:
        _log(f"Stage 1: all {n_layers} blocks already cached on disk — skipping straight to Stage 2/3")
    if not args.kl_only and not all_blocks_done:
        _log(f"Stage 1: {n_layers} layers, modes={modes_to_cal}, gsq_steps={args.gsq_steps}")
        with torch.no_grad():
            h_ref, ple_s1 = compute_initial_embeddings(
                model_cpu.model, mtype, s1_tokens, args.batch_size, dev0
            )
            h_q = h_ref.clone()
        ctx_ref = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, args.batch_size, dev0)

        t0 = time.time()
        for li in range(n_layers):
            blk_file = work_dir / f"block_{li:02d}.safetensors"
            layer = disk.materialize_layer(model_cpu, li, dev0)

            # Reference BF16 output
            ys_ref_list = []
            with torch.no_grad():
                for i in range(0, args.n_calib, args.batch_size):
                    j = min(args.n_calib, i + args.batch_size)
                    ys_ref_list.append(
                        call_decoder_layer(
                            layer,
                            mtype,
                            text_cfg_obj,
                            li,
                            h_ref[i:j].to(dev0),
                            ctx_ref,
                            pli=_pli_slice(ple_s1, slice(i, j), li, dev0),
                        ).cpu()
                    )
            ys_ref = torch.cat(ys_ref_list, dim=0)

            present_units: list[tuple[str, list[str]]] = []
            for uname, uprojs in spec["fused_units"].items():
                ps = [p for p in uprojs if _get_submod(layer, p) is not None]
                if ps:
                    present_units.append((uname, ps))

            if blk_file.is_file() and f"layer_{li:02d}" in all_stats:
                _log(f"  layer {li:02d}/{n_layers}: resumed")
                bt = load_file(str(blk_file), device="cpu")
                prop_fmt = "w5g32" if args.mode == "w5" else "lut16g32"
                prop_pfx = "w5" if args.mode == "w5" else "lut16"
                for _, ps in present_units:
                    for p in ps:
                        orig_m = _get_submod(layer, p)
                        b = orig_m.bias.detach() if getattr(orig_m, "bias", None) is not None else None
                        w_dq = _dequant_overlay_fmt(
                            prop_fmt, bt[f"{p}.{prop_pfx}_w"].to(dev0), bt[f"{p}.{prop_pfx}_s"].to(dev0)
                        )
                        _set_submod(layer, p, _EvalWrappedLinear(w_dq, b, hadamard128=had128))
                ys_q_list = []
                with torch.no_grad():
                    for i in range(0, args.n_calib, args.batch_size):
                        j = min(args.n_calib, i + args.batch_size)
                        ys_q_list.append(
                            call_decoder_layer(
                                layer,
                                mtype,
                                text_cfg_obj,
                                li,
                                h_q[i:j].to(dev0),
                                ctx_ref,
                                pli=_pli_slice(ple_s1, slice(i, j), li, dev0),
                            ).cpu()
                        )
                ys_q = torch.cat(ys_q_list, dim=0)
                disk.release_layer(model_cpu, li)
                h_ref, h_q = ys_ref, ys_q
                torch.cuda.empty_cache()
                continue

            bt_start = time.time()
            orig_projs: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
            for _, ps in present_units:
                for p in ps:
                    m = _get_submod(layer, p)
                    orig_projs[p] = (
                        m.weight.detach().to(device="cpu", dtype=torch.bfloat16).clone(),
                        m.bias.detach().clone() if getattr(m, "bias", None) is not None else None,
                    )

            eval_n = min(16, args.n_calib)
            y_var = float(ys_ref[:eval_n].float().var().clamp_min(1e-8).item())

            @torch.no_grad()
            def _eval_mse() -> float:
                se, nel = 0.0, 0
                for e0 in range(0, eval_n, args.batch_size):
                    e1 = min(eval_n, e0 + args.batch_size)
                    ob = call_decoder_layer(
                        layer,
                        mtype,
                        text_cfg_obj,
                        li,
                        h_q[e0:e1].to(dev0),
                        ctx_ref,
                        pli=_pli_slice(ple_s1, slice(e0, e1), li, dev0),
                    ).float()
                    tb = ys_ref[e0:e1].to(dev0).float()
                    se += float(F.mse_loss(ob, tb, reduction="sum").item())
                    nel += ob.numel()
                return se / max(nel, 1)

            # 1a) W8 RTN (H128), stored on CPU to keep Stage-1 VRAM lean
            packed_by_mode: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {"w8": {}}
            for p, (w_orig_cpu, _) in orig_projs.items():
                wq8, sq8 = quantize_w8g32_rtn(w_orig_cpu.to(dev0), hadamard128=had128)
                packed_by_mode["w8"][p] = (wq8.cpu(), sq8.cpu())
            torch.cuda.empty_cache()

            # 1b) GSQ for each requested low-bit mode (`lut16`, `w5`)
            for cmode in modes_to_cal:
                gsq_mods: dict[str, DenseGSQLinear] = {}
                for p, (w_orig_cpu, b_orig) in orig_projs.items():
                    gm = DenseGSQLinear(w_orig_cpu.to(dev0), mode=cmode, bias=b_orig, hadamard128=had128).to(dev0)
                    _set_submod(layer, p, gm)
                    gsq_mods[p] = gm
                torch.cuda.empty_cache()

                with torch.no_grad():
                    for gm in gsq_mods.values():
                        gm.hard = True
                    mse_rtn = _eval_mse()
                    for gm in gsq_mods.values():
                        gm.hard = False

                # Single-latent STE Adam (same proven recipe as Muse-Glimmer v3).
                # Scale z_lr to match bin width: w5 has unit bins [-16..15] (step 1.0),
                # while lut16 lives in [-1..1] (bin step ~0.12 -> ~10x smaller).
                z_lr = args.gsq_lr * 0.1 if cmode == "lut16" else args.gsq_lr
                s_lr = args.gsq_lr * 0.02
                opt = torch.optim.Adam(
                    [
                        {"params": [m.z for m in gsq_mods.values()], "lr": z_lr},
                        {"params": [m.s_delta for m in gsq_mods.values()], "lr": s_lr},
                    ],
                    foreach=True,
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=max(args.gsq_steps, 1), eta_min=min(z_lr, s_lr) * 0.05
                )
                layer.train()
                for step in range(args.gsq_steps):
                    frac = step / max(args.gsq_steps - 1, 1)
                    tau = 0.8 * (0.08**frac)
                    for gm in gsq_mods.values():
                        gm.tau = tau
                    idx = torch.randint(0, args.n_calib, (args.batch_size,))
                    xb = h_q[idx].to(dev0)
                    yb_ref = ys_ref[idx].to(dev0)
                    opt.zero_grad(set_to_none=True)
                    yb = call_decoder_layer(
                        layer,
                        mtype,
                        text_cfg_obj,
                        li,
                        xb,
                        ctx_ref,
                        pli=_pli_slice(ple_s1, idx, li, dev0),
                    )
                    loss = F.mse_loss(yb.float(), yb_ref.float())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p_t for m in gsq_mods.values() for p_t in m.parameters()], 1.0
                    )
                    opt.step()
                    sched.step()

                with torch.no_grad():
                    for gm in gsq_mods.values():
                        gm.hard = True
                    mse_gsq = _eval_mse()
                use_gsq = mse_gsq <= mse_rtn
                packed_by_mode[cmode] = {}
                for p, gm in gsq_mods.items():
                    wp_c, sp_c = gm.export_packed(rtn=not use_gsq)
                    packed_by_mode[cmode][p] = (wp_c.cpu(), sp_c.cpu())
                _log(
                    f"  L{li:02d} [{cmode}] MSE rtn={mse_rtn:.6f} -> gsq={mse_gsq:.6f} "
                    f"({'GSQ' if use_gsq else 'RTN'})"
                )
                # Replace modules before freeing optimizer so GPU memory drops immediately
                for p, (w_orig_cpu, b_orig) in orig_projs.items():
                    _set_submod(layer, p, _EvalWrappedLinear(w_orig_cpu.to(dev0), b_orig, hadamard128=False))
                del gsq_mods, opt, sched
                gc.collect()
                torch.cuda.empty_cache()

            # 1c) Per-unit drop-one-in sensitivity (variance-normalized `mse / y_var`)
            layer_stats: dict[str, dict] = {}
            save_tensors: dict[str, torch.Tensor] = {}
            for p in orig_projs:
                for cmode in [*modes_to_cal, "w8"]:
                    wq, sq = packed_by_mode[cmode][p]
                    save_tensors[f"{p}.{cmode}_w"] = wq
                    save_tensors[f"{p}.{cmode}_s"] = sq

            with torch.no_grad():
                for uname, ps in present_units:
                    vname = _vllm_unit_prefix(mtype, li, uname, ps)
                    st: dict[str, Any] = {
                        "layer": li,
                        "unit": uname,
                        "projs": ps,
                        "y_var": y_var,
                    }
                    for cmode, fmt_name in (("lut16", "lut16g32"), ("w5", "w5g32"), ("w8", "w8g32")):
                        if cmode not in packed_by_mode:
                            continue
                        tot_b = 0
                        for p in ps:
                            wq, sq = packed_by_mode[cmode][p]
                            tot_b += wq.numel() + sq.numel() * 2
                            w_dq = _dequant_overlay_fmt(fmt_name, wq.to(dev0), sq.to(dev0))
                            _set_submod(
                                layer,
                                p,
                                _EvalWrappedLinear(w_dq, orig_projs[p][1], hadamard128=had128),
                            )
                        err = _eval_mse()
                        st[f"err_{cmode}"] = err
                        st[f"rel_err_{cmode}"] = err / y_var
                        st[f"bytes_{cmode}"] = int(tot_b)
                        for p in ps:
                            _set_submod(
                                layer,
                                p,
                                _EvalWrappedLinear(orig_projs[p][0].to(dev0), orig_projs[p][1], hadamard128=False),
                            )
                    layer_stats[vname] = st

                prop_k = "w5" if args.mode == "w5" else "lut16"
                prop_fmt = "w5g32" if args.mode == "w5" else "lut16g32"
                for p in orig_projs:
                    wq, sq = packed_by_mode[prop_k][p]
                    w_dq = _dequant_overlay_fmt(prop_fmt, wq.to(dev0), sq.to(dev0))
                    _set_submod(
                        layer, p, _EvalWrappedLinear(w_dq, orig_projs[p][1], hadamard128=had128)
                    )
                ys_q_list = []
                for i in range(0, args.n_calib, args.batch_size):
                    j = min(args.n_calib, i + args.batch_size)
                    ys_q_list.append(
                        call_decoder_layer(
                            layer,
                            mtype,
                            text_cfg_obj,
                            li,
                            h_q[i:j].to(dev0),
                            ctx_ref,
                            pli=_pli_slice(ple_s1, slice(i, j), li, dev0),
                        ).cpu()
                    )
                ys_q = torch.cat(ys_q_list, dim=0)

            save_file(save_tensors, str(blk_file))
            all_stats[f"layer_{li:02d}"] = layer_stats
            stats_path.write_text(json.dumps(all_stats, indent=2))
            _log(
                f"  layer {li:02d}/{n_layers} done in {time.time() - bt_start:.1f}s "
                f"(total {time.time() - t0:.0f}s)"
            )
            disk.release_layer(model_cpu, li)
            h_ref, h_q = ys_ref, ys_q
            del orig_projs, packed_by_mode, save_tensors
            gc.collect()
            torch.cuda.empty_cache()

        # Reload a pristine meta-layer skeleton after Stage 1 so replaced
        # `_EvalWrappedLinear` / `DenseGSQLinear` wrappers can never linger into
        # Stage 2 teacher caching or Stage 3 student loading.
        del model_cpu, disk
        gc.collect()
        model_cpu, text_cfg_obj, mtype, spec = load_text_model_cpu(
            model_dir, attn_impl="sdpa", stream_layers=True
        )
        disk = model_cpu._layer_loader

    # ---------------- Stage 2: Exact RCO Allocation ----------------
    flat_stats: dict[str, dict] = {}
    for lmeta in all_stats.values():
        flat_stats.update(lmeta)
    alloc = solve_dense_rco_allocation(
        flat_stats,
        mode=args.mode,
        w5_budget_frac=args.w5_budget_frac,
        w8_budget_frac=args.w8_budget_frac,
    )
    cnt = {f: sum(1 for v in alloc.values() if v == f) for f in ("lut16g32", "w5g32", "w8g32")}
    est_bytes = sum(
        flat_stats[k][f"bytes_{'lut16' if f == 'lut16g32' else 'w5' if f == 'w5g32' else 'w8'}"]
        for k, f in alloc.items()
    )
    _log(f"Stage 2 RCO ({args.mode}): {cnt}, est dense overlay = {est_bytes / 1024**3:.2f} GiB")

    # ---------------- Stage 3: 2-GPU 1F1B Exact Tail-KL QAD ----------------
    kl_tokens = tokens_all[: args.kl_n_seqs]
    n_gpus = torch.cuda.device_count()
    use_multi = (args.stage3_multi_gpu == "on") or (args.stage3_multi_gpu == "auto" and n_gpus >= 2)
    dev1 = torch.device("cuda:1") if (use_multi and n_gpus >= 2) else dev0
    # Shift +2 layers onto cuda:0 to offset lm_head + logit chunks on cuda:1
    split_idx = min(n_layers - 1, n_layers // 2 + 2) if dev1 != dev0 else n_layers

    teacher_cache = (
        Path(args.teacher_cache)
        if args.teacher_cache
        else work_dir / f"teacher_top64_fp16_n{args.kl_n_seqs}.pt"
    )
    if teacher_cache.is_file():
        td = torch.load(teacher_cache, map_location="cpu", weights_only=True)
        t_ids, t_logp = td["ids"], td["logp"]
        _log(f"Loaded cached teacher top-64 logits {tuple(t_ids.shape)} from {teacher_cache}")
    else:
        _log(f"Caching BF16 teacher top-64 logits for {args.kl_n_seqs} seqs...")
        with torch.no_grad():
            ht, ple_t = compute_initial_embeddings(
                model_cpu.model, mtype, kl_tokens, 8, dev0
            )
            ctx_t = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, 8, dev0)
            for li in range(n_layers):
                layer = disk.materialize_layer(model_cpu, li, dev0)
                if li == 0:
                    for _u, _ps in spec["fused_units"].items():
                        for _p in _ps:
                            _sm = _get_submod(layer, _p)
                            if _sm is not None:
                                assert isinstance(_sm, nn.Linear), (
                                    f"Teacher L00.{_p} must be pristine nn.Linear, got {type(_sm)}"
                                )
                outs = []
                for i in range(0, args.kl_n_seqs, 8):
                    j = min(args.kl_n_seqs, i + 8)
                    outs.append(
                        call_decoder_layer(
                            layer,
                            mtype,
                            text_cfg_obj,
                            li,
                            ht[i:j].to(dev0),
                            ctx_t,
                            pli=_pli_slice(ple_t, slice(i, j), li, dev0),
                        ).cpu()
                    )
                ht = torch.cat(outs, dim=0)
                disk.release_layer(model_cpu, li)
                torch.cuda.empty_cache()

            fn_mod = getattr(model_cpu.model, spec["final_norm_attr"]).to(dev1)
            lm_w = model_cpu.lm_head.weight.detach().to(dev1, dtype=torch.bfloat16)

            ids_l, lp_l = [], []
            with torch.cuda.device(dev1):
                for i in range(args.kl_n_seqs):
                    hn = fn_mod(ht[i : i + 1].to(dev1)).squeeze(0)
                    logits = _compute_logits(hn, lm_w, text_cfg_obj)
                    lp = F.log_softmax(logits, dim=-1)
                    tv, ti = torch.topk(lp, k=64, dim=-1)
                    ids_l.append(ti.to(torch.int32).cpu())
                    lp_l.append(tv.to(torch.float16).cpu())
            t_ids, t_logp = torch.stack(ids_l, dim=0), torch.stack(lp_l, dim=0)
            torch.save({"ids": t_ids, "logp": t_logp}, teacher_cache)
            fn_mod.to("cpu")
            del ht, lm_w
            torch.cuda.empty_cache()

    # Load full quantized student across 1 or 2 GPUs
    _log(
        f"Stage 3 KL-QAD: loading {n_layers} layers "
        f"(L0..{split_idx-1}->cuda:0, L{split_idx}..{n_layers-1}+head->{dev1})..."
    )
    q_mods: dict[tuple[int, str], FrozenOverlayScaleLinear] = {}
    norm_params: dict[str, nn.Parameter] = {}
    trainable: list[nn.Parameter] = []
    norm_hooks: list[Any] = []

    def _enable_fp32_norm(mod: nn.Module, key: str) -> None:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        norm_params[key] = mod.weight
        trainable.append(mod.weight)
        norm_hooks.append(
            mod.register_forward_hook(lambda _m, inp, out: out.to(inp[0].dtype))
        )

    for li in range(n_layers):
        bdev = dev0 if li < split_idx else dev1
        with torch.cuda.device(bdev):
            layer = disk.materialize_layer(model_cpu, li, torch.device("cpu"))
            for p in layer.parameters():
                p.requires_grad_(False)
            bt = load_file(str(work_dir / f"block_{li:02d}.safetensors"), device="cpu")
            for uname, uprojs in spec["fused_units"].items():
                ps = [p for p in uprojs if _get_submod(layer, p) is not None]
                if not ps:
                    continue
                vname = _vllm_unit_prefix(mtype, li, uname, ps)
                fmt = alloc[vname]
                pfx = "lut16" if fmt == "lut16g32" else "w5" if fmt == "w5g32" else "w8"
                for p in ps:
                    orig_m = _get_submod(layer, p)
                    b = orig_m.bias.detach().to(bdev) if getattr(orig_m, "bias", None) is not None else None
                    fm = FrozenOverlayScaleLinear(
                        fmt,
                        bt[f"{p}.{pfx}_w"].to(bdev),
                        bt[f"{p}.{pfx}_s"].to(bdev),
                        bias=b,
                        hadamard128=had128,
                    )
                    _set_submod(layer, p, fm)
                    q_mods[(li, p)] = fm
                    trainable.append(fm.s_delta)
            layer.to(bdev)
            for mname, sub in layer.named_modules():
                if (
                    "norm" in mname.lower()
                    and hasattr(sub, "weight")
                    and isinstance(sub.weight, nn.Parameter)
                    and sub.weight.ndim == 1
                ):
                    _enable_fp32_norm(sub, f"model.layers.{li}.{mname}")
            del bt

    fn_mod = getattr(model_cpu.model, spec["final_norm_attr"])
    with torch.cuda.device(dev1):
        fn_mod.to(dev1)
        _enable_fp32_norm(fn_mod, "model.norm")
        lm_w = model_cpu.lm_head.weight.detach().to(dev1, dtype=torch.bfloat16)

    with torch.no_grad():
        h_init_all, ple_kl = compute_initial_embeddings(
            model_cpu.model, mtype, kl_tokens, 8, dev0
        )
        ctx_d0 = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, args.kl_batch_size, dev0)
        if dev1 != dev0:
            with torch.cuda.device(dev1):
                ctx_d1 = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, args.kl_batch_size, dev1)
        else:
            ctx_d1 = ctx_d0

    n_val = min(16, max(args.kl_n_seqs // 10, 4))
    val_seqs = list(range(args.kl_n_seqs - n_val, args.kl_n_seqs))
    train_seqs = list(range(0, args.kl_n_seqs - n_val))
    eff_batch = 8
    grad_accum = max(1, eff_batch // max(1, args.kl_batch_size))
    scale_opt = [m.s_delta for m in q_mods.values()]
    norm_opt = list(norm_params.values())
    opt = torch.optim.AdamW(
        [
            {"params": scale_opt, "lr": args.kl_lr, "weight_decay": 1e-4},
            {"params": norm_opt, "lr": args.kl_lr * 0.3, "weight_decay": 0.0},
        ],
        foreach=True,
    )
    sched = _make_warmup_cosine_sched(opt, max(args.kl_steps, 1), warmup_steps=10, min_ratio=0.05)
    from torch.utils.checkpoint import checkpoint

    def _run_half(
        h: torch.Tensor,
        lo: int,
        hi: int,
        dev: torch.device,
        ctx: dict,
        idxs,
        ckpt: bool,
    ) -> torch.Tensor:
        with torch.cuda.device(dev):
            for li in range(lo, hi):
                layer = model_cpu.model.layers[li]
                pli = _pli_slice(ple_kl, idxs, li, dev)
                if ckpt:
                    h = checkpoint(
                        lambda x, _l=layer, _i=li, _p=pli: call_decoder_layer(
                            _l, mtype, text_cfg_obj, _i, x, ctx, pli=_p
                        ),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = call_decoder_layer(layer, mtype, text_cfg_obj, li, h, ctx, pli=pli)
        return h

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        kl_sum, hit, cnt_tok = 0.0, 0, 0
        for vi in val_seqs:
            h = h_init_all[vi : vi + 1].to(dev0)
            h = _run_half(h, 0, split_idx, dev0, ctx_d0, slice(vi, vi + 1), ckpt=False)
            if dev1 != dev0:
                h = h.to(dev1)
                h = _run_half(h, split_idx, n_layers, dev1, ctx_d1, slice(vi, vi + 1), ckpt=False)
            with torch.cuda.device(dev1):
                hn = fn_mod(h).squeeze(0)
                ti = t_ids[vi].long().to(dev1)
                tlp = t_logp[vi].float().to(dev1)
                for c0 in range(0, hn.shape[0], 256):
                    c1 = min(hn.shape[0], c0 + 256)
                    logits = _compute_logits(hn[c0:c1], lm_w, text_cfg_obj)
                    kl_sum += float(_exact_tail_kl(logits, ti[c0:c1], tlp[c0:c1]).sum().item())
                    hit += int((logits.argmax(dim=-1) == ti[c0:c1, 0]).sum().item())
                    cnt_tok += c1 - c0
        return kl_sum / max(cnt_tok, 1), hit / max(cnt_tok, 1)

    best_kl, best_top1 = _eval_val()
    _log(f"pre-KL-QAD val: top64_tail_kl={best_kl:.5f}, top1={best_top1*100:.2f}%")
    best_linears = {k: m.export_packed() for k, m in q_mods.items()}
    best_norms = {k: p.detach().to(torch.bfloat16).cpu().clone() for k, p in norm_params.items()}

    if not args.skip_kl and args.kl_steps > 0:
        pool = ThreadPoolExecutor(max_workers=2) if (dev1 != dev0 and grad_accum > 1) else None
        t_kl0 = time.time()
        try:
            for step in range(1, args.kl_steps + 1):
                opt.zero_grad(set_to_none=True)
                step_kl = 0.0
                mb_indices = [
                    [train_seqs[int(j)] for j in torch.randint(0, len(train_seqs), (args.kl_batch_size,)).tolist()]
                    for _ in range(grad_accum)
                ]

                def _g0_fwd(idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
                    with torch.cuda.device(dev0):
                        h0 = h_init_all[idxs].to(dev0)
                        h0_out = _run_half(h0, 0, split_idx, dev0, ctx_d0, idxs, ckpt=True)
                        return h0_out, h0_out.detach().to(dev1)

                def _g1_fwd_bwd(h1_in: torch.Tensor, idxs: list[int]) -> tuple[torch.Tensor, float]:
                    with torch.cuda.device(dev1):
                        h1_leaf = h1_in.detach().requires_grad_(True)
                        h1_out = _run_half(h1_leaf, split_idx, n_layers, dev1, ctx_d1, idxs, ckpt=True)
                        hn = fn_mod(h1_out)
                        b_sz, t_sz, d_sz = hn.shape
                        hn_flat = hn.reshape(b_sz * t_sz, d_sz)
                        hn_leaf = hn_flat.detach().requires_grad_(True)
                        ti_f = t_ids[idxs].reshape(b_sz * t_sz, -1).long().to(dev1)
                        tlp_f = t_logp[idxs].reshape(b_sz * t_sz, -1).float().to(dev1)
                        tot_kl = 0.0
                        for c0 in range(0, b_sz * t_sz, 128):
                            c1 = min(b_sz * t_sz, c0 + 128)
                            logits = _compute_logits(hn_leaf[c0:c1], lm_w, text_cfg_obj)
                            kl_v = _exact_tail_kl(logits, ti_f[c0:c1], tlp_f[c0:c1])
                            loss_c = kl_v.mean() * ((c1 - c0) / (b_sz * t_sz * grad_accum))
                            loss_c.backward()
                            tot_kl += float(loss_c.item())
                        hn_flat.backward(hn_leaf.grad)
                        return h1_leaf.grad.detach().to(dev0), tot_kl

                def _g0_bwd(h0_out: torch.Tensor, g0: torch.Tensor) -> None:
                    with torch.cuda.device(dev0):
                        h0_out.backward(g0)

                if pool is not None:
                    cur_h0, cur_h1 = _g0_fwd(mb_indices[0])
                    prev_h0: torch.Tensor | None = None
                    prev_g0: torch.Tensor | None = None
                    for mb in range(grad_accum):
                        fut_g1 = pool.submit(_g1_fwd_bwd, cur_h1, mb_indices[mb])
                        if prev_h0 is not None:
                            ph0, pg0 = prev_h0, prev_g0
                            prev_h0 = prev_g0 = None
                            _g0_bwd(ph0, pg0)
                            del ph0, pg0
                        nxt_h0 = nxt_h1 = None
                        if mb + 1 < grad_accum:
                            nxt_h0, nxt_h1 = _g0_fwd(mb_indices[mb + 1])
                        g0, mb_kl = fut_g1.result()
                        step_kl += mb_kl
                        prev_h0, prev_g0 = cur_h0, g0
                        cur_h0, cur_h1 = nxt_h0, nxt_h1
                    if prev_h0 is not None:
                        _g0_bwd(prev_h0, prev_g0)
                        del prev_h0, prev_g0
                else:
                    for idxs in mb_indices:
                        h0_out, h1_in = _g0_fwd(idxs)
                        g0, mb_kl = _g1_fwd_bwd(h1_in, idxs)
                        step_kl += mb_kl
                        _g0_bwd(h0_out, g0)

                _clip_grad_norm_multidev(trainable, 0.5)
                opt.step()
                sched.step()

                if step % 10 == 0 or step == args.kl_steps:
                    v_kl, v_top1 = _eval_val()
                    mark = ""
                    if v_kl < best_kl:
                        best_kl = v_kl
                        best_linears = {k: m.export_packed() for k, m in q_mods.items()}
                        best_norms = {
                            k: p.detach().to(torch.bfloat16).cpu().clone()
                            for k, p in norm_params.items()
                        }
                        mark = " *BEST*"
                    sps = (time.time() - t_kl0) / step
                    _log(
                        f"KL-QAD step {step}/{args.kl_steps} ({sps:.1f}s/step): "
                        f"train_kl={step_kl:.5f}, val_kl={v_kl:.5f}, val_top1={v_top1*100:.2f}%{mark}"
                    )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    # ---------------- Stage 4: Fuse & Export `strix_overlay_v1` ----------------
    # Free all Stage-3 GPU/CPU state before fusing tensors so 61 GiB hosts never OOM on save_file.
    del q_mods, opt, sched, trainable, scale_opt, norm_opt, norm_params, norm_hooks
    del model_cpu, disk, h_init_all, ple_kl, t_ids, t_logp, lm_w, ctx_d0, ctx_d1
    gc.collect()
    for _d in sorted({dev0.index, dev1.index}):
        with torch.cuda.device(_d):
            torch.cuda.empty_cache()

    out_tensors: dict[str, torch.Tensor] = {}
    manifest: dict[str, dict] = {}
    for li in range(n_layers):
        lmeta = all_stats[f"layer_{li:02d}"]
        for vname, st in sorted(lmeta.items()):
            fmt = alloc[vname]
            uname = st["unit"]
            ps = st["projs"]
            per_proj = {p: best_linears.pop((li, p)) for p in ps}
            w_f, s_f = _fuse_unit_packed(
                mtype,
                uname,
                ps,
                per_proj,
                is_gemma4_k_eq_v=(li in k_eq_v_layers),
            )
            out_tensors[f"{vname}.weight"] = w_f
            out_tensors[f"{vname}.weight_scale"] = s_f
            k_logical = int(s_f.shape[1]) * GROUP_SIZE
            entry: dict[str, Any] = {
                "format": fmt,
                "group_size": GROUP_SIZE,
                "shape": [int(w_f.shape[0]), k_logical],
            }
            if had128:
                entry["hadamard128"] = True
            manifest[vname] = entry

    for nname, nw in sorted(best_norms.items()):
        out_tensors[f"{nname}.weight"] = nw.contiguous()
        manifest[nname] = {"format": "norm"}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        out_tensors,
        str(out_path),
        metadata={
            "strix_overlay_version": "1",
            "base_model": model_dir.name,
            "mode": args.mode,
            "hadamard128": "1" if had128 else "0",
            "manifest": json.dumps(manifest),
        },
    )
    h_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    _log(
        f"Wrote dense overlay {out_path} ({out_path.stat().st_size / 1024**3:.2f} GiB, "
        f"sha256={h_sha[:16]}...)"
    )

    if args.bake_out:
        from bake_strix_overlays import bake_dense_checkpoint

        bake_dense_checkpoint(model_dir, Path(args.bake_out), out_path)


# ---------------------------------------------------------------------------
# MoE Strix-Exclusive Pipeline (Qwen3.6-35B-A3B, MiniCPM-V-4.7-35B-A3B)


def run_moe_strix_pipeline(args: argparse.Namespace) -> None:
    model_dir = Path(args.model)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev0 = torch.device("cuda:0")

    model_cpu, text_cfg_obj, mtype, spec = load_text_model_cpu(
        model_dir, attn_impl="sdpa", stream_layers=True
    )
    assert spec["experts_attr"] is not None, (
        f"MoE pipeline expects MoE architecture, got {mtype} (use --arch-kind dense)"
    )
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    had128 = not args.no_hadamard128
    assert had128, "MoE Strix-H128 pipeline is designed for --hadamard128"

    _log(
        f"MoE Strix-H128+LUT16 pipeline: model={model_dir.name} ({mtype}), "
        f"moe_w8_layers={args.moe_w8_layers}, dense=100% W8+H128 baked overlay"
    )

    n_layers = len(model_cpu.model.layers)
    disk = model_cpu._layer_loader

    n_tok = max(args.n_calib, args.kl_n_seqs)
    tokens_all = _load_or_build_tokens(
        model_dir, n_tok, args.seq_len, work_dir / f"tokens_n{n_tok}_l{args.seq_len}.pt"
    )
    s1_tokens = tokens_all[: args.n_calib]

    stats_path = work_dir / "moe_stats.json"
    all_stats: dict[str, dict] = json.loads(stats_path.read_text()) if stats_path.is_file() else {}
    exp_attr = spec["experts_attr"]

    # ---------------- Stage 1: 100% W8+H128 Dense + LUT16-H128 GPTQ Experts ----------------
    all_blocks_done = all(
        (work_dir / f"block_{li:02d}.safetensors").is_file() and f"layer_{li:02d}" in all_stats
        for li in range(n_layers)
    )
    if all_blocks_done and not args.kl_only:
        _log(f"Stage 1: all {n_layers} blocks already cached on disk — skipping straight to Stage 2/3")
    if not args.kl_only and not all_blocks_done:
        with torch.no_grad():
            h_ref, _ = compute_initial_embeddings(
                model_cpu.model, mtype, s1_tokens, args.batch_size, dev0
            )
            h_q = h_ref.clone()
        ctx_ref = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, args.batch_size, dev0)
        t0 = time.time()

        for li in range(n_layers):
            blk_file = work_dir / f"block_{li:02d}.safetensors"
            layer = disk.materialize_layer(model_cpu, li, dev0)

            ys_ref_list = []
            with torch.no_grad():
                for i in range(0, args.n_calib, args.batch_size):
                    j = min(args.n_calib, i + args.batch_size)
                    ys_ref_list.append(
                        call_decoder_layer(
                            layer, mtype, text_cfg_obj, li, h_ref[i:j].to(dev0), ctx_ref
                        ).cpu()
                    )
            ys_ref = torch.cat(ys_ref_list, dim=0)

            if blk_file.is_file() and f"layer_{li:02d}" in all_stats:
                _log(f"  layer {li:02d}/{n_layers}: resumed")
                bt = load_file(str(blk_file), device="cpu")
                for _, uprojs in spec["fused_units"].items():
                    for p in uprojs:
                        if f"{p}.w8_w" in bt:
                            m = _get_submod(layer, p)
                            b = m.bias.detach() if getattr(m, "bias", None) is not None else None
                            wdq = dequant_w8g32(bt[f"{p}.w8_w"].to(dev0), bt[f"{p}.w8_s"].to(dev0))
                            _set_submod(layer, p, _EvalWrappedLinear(wdq, b, hadamard128=True))
                exp_mod = _get_submod(layer, exp_attr)
                if exp_mod is not None and "experts.gu_packed" in bt:
                    _set_submod(
                        layer,
                        exp_attr,
                        FrozenStrixH128MoEExperts(
                            bt["experts.gu_packed"].to(dev0),
                            bt["experts.gu_scale"].to(dev0),
                            bt["experts.dn_packed"].to(dev0),
                            bt["experts.dn_scale"].to(dev0),
                            exp_mod.act_fn,
                            group_size=GROUP_SIZE,
                            is_w8=False,
                        ),
                    )
                ys_q_list = []
                with torch.no_grad():
                    for i in range(0, args.n_calib, args.batch_size):
                        j = min(args.n_calib, i + args.batch_size)
                        ys_q_list.append(
                            call_decoder_layer(
                                layer, mtype, text_cfg_obj, li, h_q[i:j].to(dev0), ctx_ref
                            ).cpu()
                        )
                ys_q = torch.cat(ys_q_list, dim=0)
                disk.release_layer(model_cpu, li)
                h_ref, h_q = ys_ref, ys_q
                torch.cuda.empty_cache()
                continue

            bt_start = time.time()
            save_tensors: dict[str, torch.Tensor] = {}
            dense_units_meta: dict[str, list[str]] = {}

            # 1a) Quantize 100% of 128-aligned dense projections to W8G32 + H128
            for uname, uprojs in spec["fused_units"].items():
                ps = [p for p in uprojs if _get_submod(layer, p) is not None]
                if not ps:
                    continue
                if any(_get_submod(layer, p).weight.shape[1] % 128 != 0 for p in ps):
                    continue
                dense_units_meta[uname] = ps
                for p in ps:
                    m = _get_submod(layer, p)
                    b = m.bias.detach() if getattr(m, "bias", None) is not None else None
                    wq, sq = quantize_w8g32_rtn(m.weight.detach().to(torch.bfloat16), hadamard128=True)
                    save_tensors[f"{p}.w8_w"] = wq.cpu()
                    save_tensors[f"{p}.w8_s"] = sq.cpu()
                    wdq = dequant_w8g32(wq, sq)
                    _set_submod(layer, p, _EvalWrappedLinear(wdq, b, hadamard128=True))

            # 1b) Capture routed MoE inputs & topk_ids for Empirical Bayes LUT16+H128 GPTQ
            exp_mod = _get_submod(layer, exp_attr)
            moe_rel_err = 0.0
            if exp_mod is not None:
                xs_cap, ids_cap = [], []

                def _hook(_m, inp):
                    xs_cap.append(inp[0].detach().to(torch.bfloat16).cpu())
                    ids_cap.append(inp[1].detach().to(torch.int32).cpu())

                handle = exp_mod.register_forward_pre_hook(_hook)
                with torch.no_grad():
                    for i in range(0, args.n_calib, args.batch_size):
                        j = min(args.n_calib, i + args.batch_size)
                        call_decoder_layer(
                            layer, mtype, text_cfg_obj, li, h_q[i:j].to(dev0), ctx_ref
                        )
                handle.remove()
                xs_moe = torch.cat(xs_cap, dim=0)
                ids_moe = torch.cat(ids_cap, dim=0)

                w13_all = exp_mod.gate_up_proj.detach().cpu()
                w2_all = exp_mod.down_proj.detach().cpu()
                gu_p, gu_s, dn_p, dn_s, qst = quantize_moe_experts_lut16_h128(
                    w13_all, w2_all, exp_mod.act_fn, xs_moe, ids_moe, GROUP_SIZE, dev0
                )
                save_tensors["experts.gu_packed"] = gu_p
                save_tensors["experts.gu_scale"] = gu_s
                save_tensors["experts.dn_packed"] = dn_p
                save_tensors["experts.dn_scale"] = dn_s

                _set_submod(
                    layer,
                    exp_attr,
                    FrozenStrixH128MoEExperts(
                        gu_p.to(dev0),
                        gu_s.to(dev0),
                        dn_p.to(dev0),
                        dn_s.to(dev0),
                        exp_mod.act_fn,
                        group_size=GROUP_SIZE,
                        is_w8=False,
                    ),
                )
                ys_q_list = []
                with torch.no_grad():
                    for i in range(0, args.n_calib, args.batch_size):
                        j = min(args.n_calib, i + args.batch_size)
                        ys_q_list.append(
                            call_decoder_layer(
                                layer, mtype, text_cfg_obj, li, h_q[i:j].to(dev0), ctx_ref
                            ).cpu()
                        )
                ys_q = torch.cat(ys_q_list, dim=0)
                eval_n = min(16, args.n_calib)
                y_var = float(ys_ref[:eval_n].float().var().clamp_min(1e-8).item())
                mse = float(F.mse_loss(ys_q[:eval_n].float(), ys_ref[:eval_n].float()).item())
                moe_rel_err = mse / y_var
                _log(
                    f"  L{li:02d} LUT16+H128 MoE: rel_err={moe_rel_err:.6f} "
                    f"(tok min/med/max={qst['min_tok']}/{qst['med_tok']}/{qst['max_tok']}) "
                    f"in {time.time() - bt_start:.1f}s (total {time.time() - t0:.0f}s)"
                )
                del xs_moe, ids_moe, w13_all, w2_all
            else:
                ys_q_list = []
                with torch.no_grad():
                    for i in range(0, args.n_calib, args.batch_size):
                        j = min(args.n_calib, i + args.batch_size)
                        ys_q_list.append(
                            call_decoder_layer(
                                layer, mtype, text_cfg_obj, li, h_q[i:j].to(dev0), ctx_ref
                            ).cpu()
                        )
                ys_q = torch.cat(ys_q_list, dim=0)

            save_file(save_tensors, str(blk_file))
            all_stats[f"layer_{li:02d}"] = {
                "dense_units": dense_units_meta,
                "moe_rel_err": moe_rel_err,
            }
            stats_path.write_text(json.dumps(all_stats, indent=2))
            disk.release_layer(model_cpu, li)
            h_ref, h_q = ys_ref, ys_q
            del save_tensors
            gc.collect()
            torch.cuda.empty_cache()

        # Reload a pristine meta-layer skeleton after Stage 1 so replaced
        # `_EvalWrappedLinear` / `FrozenStrixH128MoEExperts` wrappers cannot linger
        # into Stage 2 W8-expert export or BF16 teacher caching.
        del model_cpu, disk
        gc.collect()
        model_cpu, text_cfg_obj, mtype, spec = load_text_model_cpu(
            model_dir, attn_impl="sdpa", stream_layers=True
        )
        disk = model_cpu._layer_loader

    # ---------------- Stage 2: RCO MoE W8 Layer Selection ----------------
    ranked = sorted(
        [(all_stats[f"layer_{li:02d}"]["moe_rel_err"], li) for li in range(n_layers)],
        reverse=True,
    )
    w8_moe_layers = {li for _, li in ranked[: args.moe_w8_layers]}
    _log(f"Stage 2 RCO W8+H128 MoE layers: {sorted(w8_moe_layers)}")

    for li in sorted(w8_moe_layers):
        w8_file = work_dir / f"block_{li:02d}_w8exp.safetensors"
        if w8_file.is_file():
            continue
        layer = disk.materialize_layer(model_cpu, li, dev0)
        exp_mod = _get_submod(layer, exp_attr)
        q13, s13, q2, s2 = quantize_moe_experts_w8_channel_h128(
            exp_mod.gate_up_proj.detach(), exp_mod.down_proj.detach(), dev0
        )
        save_file(
            {"w13_q": q13, "s13": s13, "w2_q": q2, "s2": s2},
            str(w8_file),
        )
        disk.release_layer(model_cpu, li)
        torch.cuda.empty_cache()

    # ---------------- Stage 3: Joint Scale + Norm KL-QAD (2-GPU 1F1B) ----------------
    kl_tokens = tokens_all[: args.kl_n_seqs]
    n_gpus = torch.cuda.device_count()
    use_multi = (args.stage3_multi_gpu == "on") or (args.stage3_multi_gpu == "auto" and n_gpus >= 2)
    dev1 = torch.device("cuda:1") if (use_multi and n_gpus >= 2) else dev0
    split_idx = min(n_layers - 1, n_layers // 2 + 2) if dev1 != dev0 else n_layers

    teacher_cache = (
        Path(args.teacher_cache)
        if args.teacher_cache
        else work_dir / f"teacher_top64_fp16_n{args.kl_n_seqs}.pt"
    )
    if teacher_cache.is_file():
        td = torch.load(teacher_cache, map_location="cpu", weights_only=True)
        t_ids, t_logp = td["ids"], td["logp"]
        _log(f"Loaded cached teacher top-64 logits {tuple(t_ids.shape)}")
    else:
        _log(f"Caching BF16 teacher top-64 logits for {args.kl_n_seqs} seqs...")
        with torch.no_grad():
            ht, _ = compute_initial_embeddings(model_cpu.model, mtype, kl_tokens, 8, dev0)
            ctx_t = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, 8, dev0)
            for li in range(n_layers):
                layer = disk.materialize_layer(model_cpu, li, dev0)
                if li == 0:
                    for _u, _ps in spec["fused_units"].items():
                        for _p in _ps:
                            _sm = _get_submod(layer, _p)
                            if _sm is not None:
                                assert isinstance(_sm, nn.Linear), (
                                    f"Teacher L00.{_p} must be pristine nn.Linear, got {type(_sm)}"
                                )
                outs = []
                for i in range(0, args.kl_n_seqs, 8):
                    j = min(args.kl_n_seqs, i + 8)
                    outs.append(
                        call_decoder_layer(
                            layer, mtype, text_cfg_obj, li, ht[i:j].to(dev0), ctx_t
                        ).cpu()
                    )
                ht = torch.cat(outs, dim=0)
                disk.release_layer(model_cpu, li)
                torch.cuda.empty_cache()
            fn_mod = getattr(model_cpu.model, spec["final_norm_attr"]).to(dev1)
            lm_w = model_cpu.lm_head.weight.detach().to(dev1, dtype=torch.bfloat16)
            ids_l, lp_l = [], []
            with torch.cuda.device(dev1):
                for i in range(args.kl_n_seqs):
                    hn = fn_mod(ht[i : i + 1].to(dev1)).squeeze(0)
                    logits = _compute_logits(hn, lm_w, text_cfg_obj)
                    lp = F.log_softmax(logits, dim=-1)
                    tv, ti = torch.topk(lp, k=64, dim=-1)
                    ids_l.append(ti.to(torch.int32).cpu())
                    lp_l.append(tv.to(torch.float16).cpu())
            t_ids, t_logp = torch.stack(ids_l, dim=0), torch.stack(lp_l, dim=0)
            torch.save({"ids": t_ids, "logp": t_logp}, teacher_cache)
            fn_mod.to("cpu")
            del ht, lm_w
            torch.cuda.empty_cache()

    dense_mods: dict[tuple[int, str], FrozenOverlayScaleLinear] = {}
    moe_mods: dict[int, FrozenStrixH128MoEExperts] = {}
    norm_params: dict[str, nn.Parameter] = {}
    scale_params: list[nn.Parameter] = []
    norm_opt_params: list[nn.Parameter] = []
    norm_hooks: list[Any] = []

    def _enable_fp32_norm_moe(mod: nn.Module, key: str) -> None:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        norm_params[key] = mod.weight
        norm_opt_params.append(mod.weight)
        norm_hooks.append(
            mod.register_forward_hook(lambda _m, inp, out: out.to(inp[0].dtype))
        )

    for li in range(n_layers):
        bdev = dev0 if li < split_idx else dev1
        with torch.cuda.device(bdev):
            layer = disk.materialize_layer(model_cpu, li, torch.device("cpu"), skip_experts=True)
            for p in layer.parameters():
                p.requires_grad_(False)
            bt = load_file(str(work_dir / f"block_{li:02d}.safetensors"), device="cpu")
            for _, ps in all_stats[f"layer_{li:02d}"]["dense_units"].items():
                for p in ps:
                    m = _get_submod(layer, p)
                    b = m.bias.detach().to(bdev) if getattr(m, "bias", None) is not None else None
                    fm = FrozenOverlayScaleLinear(
                        "w8g32", bt[f"{p}.w8_w"].to(bdev), bt[f"{p}.w8_s"].to(bdev), bias=b, hadamard128=True
                    )
                    _set_submod(layer, p, fm)
                    dense_mods[(li, p)] = fm
                    scale_params.append(fm.s_delta)

            exp_mod = _get_submod(layer, exp_attr)
            if exp_mod is not None:
                if li in w8_moe_layers:
                    w8t = load_file(str(work_dir / f"block_{li:02d}_w8exp.safetensors"), device="cpu")
                    em = FrozenStrixH128MoEExperts(
                        w8t["w13_q"].to(bdev),
                        w8t["s13"].to(bdev),
                        w8t["w2_q"].to(bdev),
                        w8t["s2"].to(bdev),
                        exp_mod.act_fn,
                        group_size=GROUP_SIZE,
                        is_w8=True,
                    )
                else:
                    em = FrozenStrixH128MoEExperts(
                        bt["experts.gu_packed"].to(bdev),
                        bt["experts.gu_scale"].to(bdev),
                        bt["experts.dn_packed"].to(bdev),
                        bt["experts.dn_scale"].to(bdev),
                        exp_mod.act_fn,
                        group_size=GROUP_SIZE,
                        is_w8=False,
                    )
                _set_submod(layer, exp_attr, em)
                moe_mods[li] = em
                scale_params.extend([em.d_row13, em.d_col13, em.d_row2, em.d_col2])

            layer.to(bdev)
            for mname, sub in layer.named_modules():
                if (
                    "norm" in mname.lower()
                    and hasattr(sub, "weight")
                    and isinstance(sub.weight, nn.Parameter)
                    and sub.weight.ndim == 1
                ):
                    _enable_fp32_norm_moe(sub, f"model.layers.{li}.{mname}")
            del bt

    fn_mod = getattr(model_cpu.model, spec["final_norm_attr"])
    with torch.cuda.device(dev1):
        fn_mod.to(dev1)
        _enable_fp32_norm_moe(fn_mod, "model.norm")
        lm_w = model_cpu.lm_head.weight.detach().to(dev1, dtype=torch.bfloat16)

    with torch.no_grad():
        h_init_all, _ = compute_initial_embeddings(model_cpu.model, mtype, kl_tokens, 8, dev0)
        ctx_d0 = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, args.kl_batch_size, dev0)
        if dev1 != dev0:
            with torch.cuda.device(dev1):
                ctx_d1 = prepare_layer_ctx(model_cpu.model, mtype, args.seq_len, args.kl_batch_size, dev1)
        else:
            ctx_d1 = ctx_d0

    all_trainable = scale_params + norm_opt_params
    n_val = min(16, max(args.kl_n_seqs // 10, 4))
    val_seqs = list(range(args.kl_n_seqs - n_val, args.kl_n_seqs))
    train_seqs = list(range(0, args.kl_n_seqs - n_val))
    grad_accum = max(1, 8 // max(1, args.kl_batch_size))
    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": args.kl_lr, "weight_decay": 1e-4},
            {"params": norm_opt_params, "lr": args.kl_lr * 0.3, "weight_decay": 0.0},
        ],
        foreach=True,
    )
    sched = _make_warmup_cosine_sched(opt, max(args.kl_steps, 1), warmup_steps=10, min_ratio=0.05)
    from torch.utils.checkpoint import checkpoint

    def _run_half(h: torch.Tensor, lo: int, hi: int, dev: torch.device, ctx: dict, ckpt: bool) -> torch.Tensor:
        with torch.cuda.device(dev):
            for li in range(lo, hi):
                layer = model_cpu.model.layers[li]
                if ckpt:
                    h = checkpoint(
                        lambda x, _l=layer, _i=li: call_decoder_layer(_l, mtype, text_cfg_obj, _i, x, ctx),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = call_decoder_layer(layer, mtype, text_cfg_obj, li, h, ctx)
        return h

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        kl_sum, hit, cnt_tok = 0.0, 0, 0
        for vi in val_seqs:
            h = h_init_all[vi : vi + 1].to(dev0)
            h = _run_half(h, 0, split_idx, dev0, ctx_d0, ckpt=False)
            if dev1 != dev0:
                h = h.to(dev1)
                h = _run_half(h, split_idx, n_layers, dev1, ctx_d1, ckpt=False)
            with torch.cuda.device(dev1):
                hn = fn_mod(h).squeeze(0)
                ti = t_ids[vi].long().to(dev1)
                tlp = t_logp[vi].float().to(dev1)
                for c0 in range(0, hn.shape[0], 256):
                    c1 = min(hn.shape[0], c0 + 256)
                    logits = _compute_logits(hn[c0:c1], lm_w, text_cfg_obj)
                    kl_sum += float(_exact_tail_kl(logits, ti[c0:c1], tlp[c0:c1]).sum().item())
                    hit += int((logits.argmax(dim=-1) == ti[c0:c1, 0]).sum().item())
                    cnt_tok += c1 - c0
        return kl_sum / max(cnt_tok, 1), hit / max(cnt_tok, 1)

    best_kl, best_top1 = _eval_val()
    _log(f"pre-KL-QAD val: top64_tail_kl={best_kl:.5f}, top1={best_top1*100:.2f}%")
    best_dense = {k: m.export_packed() for k, m in dense_mods.items()}
    best_moe_s = {li: m.export_scales() for li, m in moe_mods.items()}
    best_norms = {k: p.detach().to(torch.bfloat16).cpu().clone() for k, p in norm_params.items()}

    if not args.skip_kl and args.kl_steps > 0:
        pool = ThreadPoolExecutor(max_workers=2) if (dev1 != dev0 and grad_accum > 1) else None
        t_kl0 = time.time()
        try:
            for step in range(1, args.kl_steps + 1):
                opt.zero_grad(set_to_none=True)
                step_kl = 0.0
                mb_indices = [
                    [train_seqs[int(j)] for j in torch.randint(0, len(train_seqs), (args.kl_batch_size,)).tolist()]
                    for _ in range(grad_accum)
                ]

                def _g0_fwd(idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
                    with torch.cuda.device(dev0):
                        h0 = h_init_all[idxs].to(dev0)
                        h0_out = _run_half(h0, 0, split_idx, dev0, ctx_d0, ckpt=True)
                        return h0_out, h0_out.detach().to(dev1)

                def _g1_fwd_bwd(h1_in: torch.Tensor, idxs: list[int]) -> tuple[torch.Tensor, float]:
                    with torch.cuda.device(dev1):
                        h1_leaf = h1_in.detach().requires_grad_(True)
                        h1_out = _run_half(h1_leaf, split_idx, n_layers, dev1, ctx_d1, ckpt=True)
                        hn = fn_mod(h1_out)
                        b_sz, t_sz, d_sz = hn.shape
                        hn_flat = hn.reshape(b_sz * t_sz, d_sz)
                        hn_leaf = hn_flat.detach().requires_grad_(True)
                        ti_f = t_ids[idxs].reshape(b_sz * t_sz, -1).long().to(dev1)
                        tlp_f = t_logp[idxs].reshape(b_sz * t_sz, -1).float().to(dev1)
                        tot_kl = 0.0
                        for c0 in range(0, b_sz * t_sz, 128):
                            c1 = min(b_sz * t_sz, c0 + 128)
                            logits = _compute_logits(hn_leaf[c0:c1], lm_w, text_cfg_obj)
                            kl_v = _exact_tail_kl(logits, ti_f[c0:c1], tlp_f[c0:c1])
                            loss_c = kl_v.mean() * ((c1 - c0) / (b_sz * t_sz * grad_accum))
                            loss_c.backward()
                            tot_kl += float(loss_c.item())
                        hn_flat.backward(hn_leaf.grad)
                        return h1_leaf.grad.detach().to(dev0), tot_kl

                def _g0_bwd(h0_out: torch.Tensor, g0: torch.Tensor) -> None:
                    with torch.cuda.device(dev0):
                        h0_out.backward(g0)

                if pool is not None:
                    cur_h0, cur_h1 = _g0_fwd(mb_indices[0])
                    prev_h0 = prev_g0 = None
                    for mb in range(grad_accum):
                        fut_g1 = pool.submit(_g1_fwd_bwd, cur_h1, mb_indices[mb])
                        if prev_h0 is not None:
                            ph0, pg0 = prev_h0, prev_g0
                            prev_h0 = prev_g0 = None
                            _g0_bwd(ph0, pg0)
                            del ph0, pg0
                        nxt_h0 = nxt_h1 = None
                        if mb + 1 < grad_accum:
                            nxt_h0, nxt_h1 = _g0_fwd(mb_indices[mb + 1])
                        g0, mb_kl = fut_g1.result()
                        step_kl += mb_kl
                        prev_h0, prev_g0 = cur_h0, g0
                        cur_h0, cur_h1 = nxt_h0, nxt_h1
                    if prev_h0 is not None:
                        _g0_bwd(prev_h0, prev_g0)
                        del prev_h0, prev_g0
                else:
                    for idxs in mb_indices:
                        h0_out, h1_in = _g0_fwd(idxs)
                        g0, mb_kl = _g1_fwd_bwd(h1_in, idxs)
                        step_kl += mb_kl
                        _g0_bwd(h0_out, g0)

                _clip_grad_norm_multidev(all_trainable, 0.5)
                opt.step()
                sched.step()

                if step % 10 == 0 or step == args.kl_steps:
                    v_kl, v_top1 = _eval_val()
                    mark = ""
                    if v_kl < best_kl:
                        best_kl = v_kl
                        best_dense = {k: m.export_packed() for k, m in dense_mods.items()}
                        best_moe_s = {li: m.export_scales() for li, m in moe_mods.items()}
                        best_norms = {
                            k: p.detach().to(torch.bfloat16).cpu().clone()
                            for k, p in norm_params.items()
                        }
                        mark = " *BEST*"
                    sps = (time.time() - t_kl0) / step
                    _log(
                        f"KL-QAD step {step}/{args.kl_steps} ({sps:.1f}s/step): "
                        f"train_kl={step_kl:.5f}, val_kl={v_kl:.5f}, val_top1={v_top1*100:.2f}%{mark}"
                    )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    # ---------------- Stage 4: Standalone Strix-H128 MoE Export ----------------
    lp = spec["layer_prefix"]
    g_name, u_name, d_name = spec["expert_key_names"]

    # 4a) Write baked dense W8+H128 overlay (`strix_overlay.safetensors`)
    ov_tensors: dict[str, torch.Tensor] = {}
    ov_manifest: dict[str, dict] = {}
    drop_raw_keys: set[str] = set()

    for li in range(n_layers):
        for uname, ps in all_stats[f"layer_{li:02d}"]["dense_units"].items():
            vname = _vllm_unit_prefix(mtype, li, uname, ps)
            per_proj = {p: best_dense[(li, p)] for p in ps}
            w_f, s_f = _fuse_unit_packed(mtype, uname, ps, per_proj)
            ov_tensors[f"{vname}.weight"] = w_f
            ov_tensors[f"{vname}.weight_scale"] = s_f
            ov_manifest[vname] = {
                "format": "w8g32",
                "group_size": GROUP_SIZE,
                "shape": [int(w_f.shape[0]), int(s_f.shape[1]) * GROUP_SIZE],
                "hadamard128": True,
            }
            for p in ps:
                drop_raw_keys.add(f"{lp}.{li}.{p}.weight")

    for nname, nw in sorted(best_norms.items()):
        ov_tensors[f"{nname}.weight"] = nw.contiguous()
        ov_manifest[nname] = {"format": "norm"}

    ov_path = out_dir / "strix_overlay.safetensors"
    save_file(
        ov_tensors,
        str(ov_path),
        metadata={
            "strix_overlay_version": "1",
            "base_model": model_dir.name,
            "hadamard128": "1",
            "manifest": json.dumps(ov_manifest),
        },
    )
    _log(f"Wrote baked dense W8+H128 overlay {ov_path} ({ov_path.stat().st_size / 1024**3:.2f} GiB)")

    # 4b) Stream base shards (dropping raw BF16 experts + raw dense weights), emit LUT16/W8 experts
    expert_drop: set[str] = set()
    for li in range(n_layers):
        expert_drop.add(f"{lp}.{li}.{exp_attr}.gate_up_proj")
        expert_drop.add(f"{lp}.{li}.{exp_attr}.down_proj")
        bt = load_file(str(work_dir / f"block_{li:02d}.safetensors"), device="cpu")
        if "experts.gu_packed" in bt:
            e_cnt = int(bt["experts.gu_packed"].shape[0])
            for ei in range(e_cnt):
                for wn in (g_name, u_name, d_name):
                    expert_drop.add(f"{lp}.{li}.{exp_attr}.{ei}.{wn}.weight")

    norm_raw_replace: dict[str, torch.Tensor] = {}
    for nname, nw in best_norms.items():
        if nname == "model.norm":
            norm_raw_replace[spec["final_norm_key"]] = nw
        else:
            norm_raw_replace[nname.replace("model.layers.", f"{lp}.", 1) + ".weight"] = nw

    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 0
    weight_map: dict[str, str] = {}
    total_bytes = 0
    tmp_shards: list[Path] = []
    max_shard_bytes = 4_500_000_000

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
        cur_shard[k] = t.contiguous()
        cur_bytes += tb
        total_bytes += tb

    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in drop_raw_keys or k in expert_drop:
                    continue
                if k in norm_raw_replace:
                    _add(k, norm_raw_replace[k])
                else:
                    _add(k, f.get_tensor(k))

    # Emit quantized routed experts per layer
    w4_targets: list[str] = []
    w8_targets: list[str] = []
    for li in range(n_layers):
        s13, s2 = best_moe_s[li]
        if li in w8_moe_layers:
            w8t = load_file(str(work_dir / f"block_{li:02d}_w8exp.safetensors"), device="cpu")
            w13_q, w2_q = w8t["w13_q"], w8t["w2_q"]
            e_cnt = int(w13_q.shape[0])
            i_dim = int(w13_q.shape[1]) // 2
            for ei in range(e_cnt):
                base = f"{lp}.{li}.{exp_attr}.{ei}"
                _add(f"{base}.{g_name}.weight", w13_q[ei, :i_dim])
                _add(f"{base}.{g_name}.weight_scale", s13[ei, :i_dim])
                _add(f"{base}.{u_name}.weight", w13_q[ei, i_dim:])
                _add(f"{base}.{u_name}.weight_scale", s13[ei, i_dim:])
                _add(f"{base}.{d_name}.weight", w2_q[ei])
                _add(f"{base}.{d_name}.weight_scale", s2[ei])
            w8_targets.append(f"re:^.*layers\\.{li}\\.{exp_attr.replace('.', '\\.')}\\..*$")
        else:
            bt = load_file(str(work_dir / f"block_{li:02d}.safetensors"), device="cpu")
            gu_p, dn_p = bt["experts.gu_packed"], bt["experts.dn_packed"]
            e_cnt = int(gu_p.shape[0])
            i_dim = int(gu_p.shape[1]) // 2
            h_dim = int(gu_p.shape[2]) * 8
            for ei in range(e_cnt):
                base = f"{lp}.{li}.{exp_attr}.{ei}"
                _add(f"{base}.{g_name}.weight_packed", gu_p[ei, :i_dim])
                _add(f"{base}.{g_name}.weight_scale", s13[ei, :i_dim].to(torch.bfloat16))
                _add(f"{base}.{g_name}.weight_shape", torch.tensor([i_dim, h_dim], dtype=torch.int64))
                _add(f"{base}.{u_name}.weight_packed", gu_p[ei, i_dim:])
                _add(f"{base}.{u_name}.weight_scale", s13[ei, i_dim:].to(torch.bfloat16))
                _add(f"{base}.{u_name}.weight_shape", torch.tensor([i_dim, h_dim], dtype=torch.int64))
                _add(f"{base}.{d_name}.weight_packed", dn_p[ei])
                _add(f"{base}.{d_name}.weight_scale", s2[ei].to(torch.bfloat16))
                _add(f"{base}.{d_name}.weight_shape", torch.tensor([h_dim, i_dim], dtype=torch.int64))
            w4_targets.append(f"re:^.*layers\\.{li}\\.{exp_attr.replace('.', '\\.')}\\..*$")
    _flush()

    n_sh = len(tmp_shards)
    rename_map: dict[str, str] = {}
    for i, tp in enumerate(tmp_shards, 1):
        fname = f"model-{i:05d}-of-{n_sh:05d}.safetensors"
        tp.replace(out_dir / fname)
        rename_map[tp.name] = fname
    weight_map = {k: rename_map[v] for k, v in weight_map.items()}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
    )

    for p in model_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in (
            "model.safetensors.index.json",
            "config.json",
            "README.md",
        ):
            shutil.copy2(p, out_dir / p.name)

    # Mixed `compressed-tensors` config_groups (W4-LUT16-H128 + RCO W8-H128) + baked dense overlay
    ignore_list = list(spec["ignore"]) + [
        "re:.*self_attn.*",
        "re:.*linear_attn.*",
        "re:.*shared_expert.*",
        "re:.*mlp\\.gate$",
    ]
    groups: dict[str, dict] = {
        "group_0": {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": w4_targets,
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": GROUP_SIZE,
                "num_bits": 4,
                "observer": "mse",
                "observer_kwargs": {},
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }
    }
    if w8_targets:
        act_i8 = {
            "actorder": None,
            "block_structure": None,
            "dynamic": True,
            "group_size": None,
            "num_bits": 8,
            "observer": None,
            "observer_kwargs": {},
            "scale_dtype": None,
            "strategy": "token",
            "symmetric": True,
            "type": "int",
            "zp_dtype": None,
        }
        w_i8 = dict(act_i8, dynamic=False, observer="mse", strategy="channel")
        groups["group_1"] = {
            "format": "int-quantized",
            "input_activations": act_i8,
            "output_activations": None,
            "targets": w8_targets,
            "weights": w_i8,
        }

    cfg_out = json.loads(json.dumps(cfg_raw))
    cfg_out["quantization_config"] = {
        "config_groups": groups,
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": sorted(set(ignore_list)),
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.16.0",
    }
    cfg_out["strix_expert_hadamard"] = 128
    cfg_out["strix_w4_lut"] = "lut16"
    cfg_out["strix_overlay"] = "strix_overlay.safetensors"
    if isinstance(cfg_out.get("text_config"), dict):
        cfg_out["text_config"]["strix_expert_hadamard"] = 128
        cfg_out["text_config"]["strix_w4_lut"] = "lut16"
        cfg_out["text_config"]["strix_overlay"] = "strix_overlay.safetensors"
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
    _log(
        f"DONE MoE Strix-H128+LUT16 export -> {out_dir} "
        f"({(total_bytes + ov_path.stat().st_size) / 1024**3:.2f} GiB total)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local BF16 checkpoint directory")
    ap.add_argument("--work-dir", required=True, help="Resumable work directory")
    ap.add_argument("--out", required=True, help="Output overlay .safetensors (dense) or checkpoint dir (MoE)")
    ap.add_argument("--bake-out", default="", help="Optional standalone baked checkpoint dir (dense mode)")
    ap.add_argument("--arch-kind", choices=("auto", "dense", "moe"), default="auto")
    ap.add_argument("--mode", choices=("mix", "w5", "lut16"), default="mix", help="Dense RCO mode")
    ap.add_argument("--no-hadamard128", action="store_true", help="Disable hadamard128 (debug only)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--gsq-steps", type=int, default=100)
    ap.add_argument("--gsq-lr", type=float, default=1e-2)
    ap.add_argument("--w5-budget-frac", type=float, default=0.25)
    ap.add_argument("--w8-budget-frac", type=float, default=0.15)
    ap.add_argument("--moe-w8-layers", type=int, default=3)
    ap.add_argument("--teacher-cache", default="")
    ap.add_argument("--kl-n-seqs", type=int, default=256)
    ap.add_argument("--kl-steps", type=int, default=160)
    ap.add_argument("--kl-lr", type=float, default=1e-4)
    ap.add_argument("--kl-batch-size", type=int, default=2)
    ap.add_argument("--stage3-multi-gpu", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--kl-only", action="store_true")
    ap.add_argument("--skip-kl", action="store_true")
    args = ap.parse_args()

    kind = args.arch_kind
    if kind == "auto":
        _, spec = detect_arch_spec(Path(args.model))
        kind = "moe" if _is_moe_checkpoint(Path(args.model), spec) else "dense"

    if kind == "dense":
        run_dense_strix_pipeline(args)
    else:
        run_moe_strix_pipeline(args)


if __name__ == "__main__":
    main()
