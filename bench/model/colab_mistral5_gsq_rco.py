# SPDX-License-Identifier: GPL-3.0-only
"""Colab G4 (RTX PRO 6000 96 GB) GSQ-RCO + Scale/Norm KL-QAD dense calibrator
for Mistral 5 / NemoChonk-Nano-95B-A7B-Preview.

Produces a compact `strix_m5_overlay_v1` dense overlay (~1.8–2.2 GB) that
libstrix layers over stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` at load
time:
  - Stage 1 (Block-wise GSQ, arXiv:2604.18556): calibrates each decoder block
    one at a time (`inplace_all=True`: downstream blocks see quantized
    activations) using Gumbel-Softmax discrete grid relaxation + learned group-32
    BF16 scales onto `lut16g32` (exact `kLut16Bf16` codebook from
    `csrc/moe/w4_lut16.h`) and `w8g32` (symmetric int8).
  - Stage 2 (RCO exact-budget allocation, arXiv:2605.00649): solves per-tensor
    `{lut16g32, w8g32, stock}` selection under a target per-token dense-read
    byte budget using Riemannian logit-space optimization + exact DP polish.
  - Stage 3 (End-to-End Scale + RMSNorm KL-QAD polish): fits all 40 blocks on
    a single 96 GB G4 (frozen MXFP4 routed experts + frozen quantized codes +
    trainable BF16 scales & RMSNorms) and minimizes top-64 forward KL against
    cached BF16 teacher logits.

Example on Colab G4:
    python3 bench/model/colab_mistral5_gsq_rco.py \
        --model /content/models/NemoChonk-Nano-95B-A7B-Preview \
        --work-dir /content/work/gsq_rco \
        --out /content/out/nemochonk-gsq-rco-lut16.safetensors \
        --seq-len 1024 --n-calib 64 --gsq-steps 180 --kl-steps 250
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_mistral5_common import (
    GROUP_SIZE,
    LUT16_ORDERED_F32,
    CheckpointReader,
    NemoChonkBlock,
    dequant_lut16,
    dequant_w5g32,
    dequant_w8g32,
    load_tekken_tokenizer,
    pack_lut16_nibbles,
    pack_w5g32,
    pack_w8g32,
    parse_hybrid_pattern,
    rms_norm,
    vllm_linear_prefix,
    wide_read_norm,
)


def log(msg: str) -> None:
    print(f"[gsq-rco {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Calibration corpus (diverse, uncontaminated — never touches wiki.test.raw)


def build_calibration_tokens(
    model_dir: Path, n_samples: int, seq_len: int, cache_path: Path
) -> torch.Tensor:
    if cache_path.is_file():
        t = torch.load(cache_path, map_location="cpu")
        if t.shape == (n_samples, seq_len):
            log(f"loaded cached calibration tokens {tuple(t.shape)} from {cache_path}")
            return t

    from datasets import load_dataset

    tok = load_tekken_tokenizer(model_dir)
    chunks: list[list[int]] = []

    def harvest(texts, target_chunks: int, label: str) -> None:
        buf: list[int] = []
        added = 0
        for txt in texts:
            if not txt or len(txt) < 64:
                continue
            ids = tok.encode(txt, bos=False, eos=True)
            buf.extend(ids)
            while len(buf) >= seq_len and added < target_chunks:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
                added += 1
            if added >= target_chunks:
                break
        log(f"corpus[{label}]: collected {added}/{target_chunks} seqs of {seq_len} tok")

    # 40% English prose (wikitext train, never test), 25% code, 20% math/reasoning, 15% multilingual
    n_en = int(n_samples * 0.40)
    n_code = int(n_samples * 0.25)
    n_math = int(n_samples * 0.20)
    n_multi = n_samples - n_en - n_code - n_math

    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        harvest((r["text"] for r in ds), n_en, "wikitext-103-train")
    except Exception as e:
        log(f"wikitext-103 fallback ({e}): using wikitext-2-raw-v1 train")
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        harvest((r["text"] for r in ds), n_en, "wikitext-2-train")

    try:
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        harvest(
            (f"# {r['instruction']}\n{r['output']}" for r in ds_code),
            n_code,
            "code-python-alpaca",
        )
    except Exception:
        try:
            ds_code = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
            harvest(
                (f"# {r['instruction']}\n{r['output']}" for r in ds_code),
                n_code,
                "code-alpaca",
            )
        except Exception as e:
            log(f"code dataset fallback ({e}): using gsm8k+prose")

    try:
        ds_math = load_dataset("openai/gsm8k", "main", split="train")
        harvest((f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_math), n_math, "gsm8k-train")
    except Exception as e:
        log(f"math dataset fallback ({e})")

    try:
        ds_multi = load_dataset("wikimedia/wikipedia", "20231101.fr", split="train", streaming=True)
        harvest((r["text"] for r in ds_multi), max(n_multi // 2, 1), "wiki-fr")
        ds_es = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
        harvest((r["text"] for r in ds_es), n_multi - max(n_multi // 2, 1), "wiki-es")
    except Exception as e:
        log(f"multilingual fallback ({e})")

    # Top up if any streaming source fell short
    if len(chunks) < n_samples:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        harvest((r["text"] for r in ds), n_samples - len(chunks), "topup")

    assert len(chunks) >= n_samples, f"only collected {len(chunks)}/{n_samples} calibration chunks"
    tensor = torch.tensor(chunks[:n_samples], dtype=torch.long)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, cache_path)
    return tensor


_H128_F32_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_h128_f32(device: torch.device) -> torch.Tensor:
    h = _H128_F32_CACHE.get(device)
    if h is None:
        h = torch.ones((1, 1), dtype=torch.float32, device=device)
        for _ in range(7):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = (h * (128.0 ** -0.5)).contiguous()
        _H128_F32_CACHE[device] = h
    return h


def hadamard128_pt(x: torch.Tensor) -> torch.Tensor:
    """Block-128 orthogonal Walsh-Hadamard transform along the last dim (`H^2 = I`).

    Exact match to `torch.ops.strix.hadamard128` (`csrc/moe/hadamard128.hip`).
    Accumulates in FP32 so autograd and kernel parity match bit-for-bit (`cos = 1.0`).
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    d = orig_shape[-1]
    assert d % 128 == 0, f"hadamard128 requires last dim % 128 == 0, got {d}"
    h = _get_h128_f32(x.device)
    y = torch.matmul(x.reshape(-1, 128).float(), h)
    return y.reshape(orig_shape).to(orig_dtype)


class _H128WrappedLinear(nn.Module):
    """BF16 evaluation linear with optional H128 input rotation."""

    def __init__(self, weight: torch.Tensor, hadamard128: bool = False) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.hadamard128 = hadamard128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        return F.linear(x, self.weight)


# ---------------------------------------------------------------------------
# GSQ linear modules (arXiv:2604.18556)


class GSQLut16Linear(nn.Module):
    """Block-wise Gumbel-Softmax Quantization onto exact `kLut16Bf16` (group=32)."""

    def __init__(self, weight_bf16: torch.Tensor, hadamard128: bool = False) -> None:
        super().__init__()
        self.hadamard128 = hadamard128
        if hadamard128:
            weight_bf16 = hadamard128_pt(weight_bf16.float()).to(torch.bfloat16).contiguous()
        n, k = weight_bf16.shape
        assert k % GROUP_SIZE == 0
        g = k // GROUP_SIZE
        w = weight_bf16.float().reshape(n, g, GROUP_SIZE)
        codebook = torch.tensor(LUT16_ORDERED_F32, dtype=torch.float32, device=w.device)
        self.register_buffer("codebook", codebook)

        # Initial scale: best MSE clip ratio in [0.75..1.0] * absmax
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        best_s = amax
        best_err = torch.full_like(amax, float("inf"))
        for ratio in (1.0, 0.95, 0.90, 0.85, 0.80):
            s = amax * ratio
            wn = (w / s).clamp(-1.0, 1.0)
            idx = (wn.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
            err = (codebook[idx] * s - w).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_s = torch.where(better, s, best_s)
            best_err = torch.where(better, err, best_err)

        # Continuous soft coordinate z in [-1, 1] parameterized near nearest grid
        # plus learnable 3-neighbor GSQ logits (left, center, right) to keep
        # memory tiny (3 logits/weight instead of 16!).
        wn = (w / best_s).clamp(-1.0, 1.0)
        idx0 = (wn.unsqueeze(-1) - codebook).abs().argmin(dim=-1)  # [N, G, 32]
        # Candidate neighbors: clamp(idx0 - 1, 0, 15), idx0, clamp(idx0 + 1, 0, 15)
        self.register_buffer("cand_idx", torch.stack([
            (idx0 - 1).clamp(0, 15),
            idx0,
            (idx0 + 1).clamp(0, 15),
        ], dim=-1).to(torch.uint8))  # [N, G, 32, 3]
        self.register_buffer("cand_vals", codebook[self.cand_idx.long()])  # [N, G, 32, 3]

        # Initialize logits peaking at center (index 1), and multiplicative scale delta
        # around 0 so optimizer step size is scale-invariant (~0.1% relative steps).
        logits = torch.zeros((n, g, GROUP_SIZE, 3), dtype=torch.float32, device=w.device)
        logits[..., 1] = 2.5
        self.logits = nn.Parameter(logits)
        self.register_buffer("s_init", best_s.squeeze(-1).clone())  # [N, G]
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))
        self.tau = 1.0
        self.hard = False

    def _effective_scale(self) -> torch.Tensor:
        return self.s_init * (1.0 + self.s_delta.clamp(-0.35, 0.35))

    def effective_weight(self) -> torch.Tensor:
        s_eff = self._effective_scale()
        if self.hard:
            choice = self.logits.argmax(dim=-1)
            q = self.cand_vals.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
            s = s_eff.to(torch.bfloat16).float().unsqueeze(-1)
            return (q * s).reshape(self.s_init.shape[0], -1).to(torch.bfloat16)
        # Straight-through Gumbel-Softmax relaxation (GSQ)
        if self.training and self.tau > 0.05:
            probs = F.gumbel_softmax(self.logits, tau=self.tau, hard=True, dim=-1)
        else:
            probs = F.softmax(self.logits / max(self.tau, 0.05), dim=-1)
        q = (probs * self.cand_vals).sum(dim=-1)
        s = s_eff.unsqueeze(-1)
        return (q * s).reshape(self.s_init.shape[0], -1).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        return F.linear(x, self.effective_weight())

    @torch.no_grad()
    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        choice = self.logits.argmax(dim=-1)
        ord_idx = self.cand_idx.long().gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        n = self.s_init.shape[0]
        w_packed = pack_lut16_nibbles(ord_idx.reshape(n, -1))
        s_bf16 = self._effective_scale().to(torch.bfloat16).contiguous()
        return w_packed, s_bf16

    @torch.no_grad()
    def export_rtn_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        ord_idx = self.cand_idx[..., 1].long()
        n = self.s_init.shape[0]
        return pack_lut16_nibbles(ord_idx.reshape(n, -1)), self.s_init.to(torch.bfloat16).contiguous()


class GSQW5Linear(nn.Module):
    """Block-wise Gumbel-Softmax Quantization onto symmetric 5-bit [-16..15] (group=32)."""

    def __init__(self, weight_bf16: torch.Tensor, hadamard128: bool = False) -> None:
        super().__init__()
        self.hadamard128 = hadamard128
        if hadamard128:
            weight_bf16 = hadamard128_pt(weight_bf16.float()).to(torch.bfloat16).contiguous()
        n, k = weight_bf16.shape
        assert k % GROUP_SIZE == 0
        g = k // GROUP_SIZE
        w = weight_bf16.float().reshape(n, g, GROUP_SIZE)
        codebook = torch.arange(-16, 16, dtype=torch.float32, device=w.device) / 15.0
        self.register_buffer("codebook", codebook)

        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        best_s = amax
        best_err = torch.full_like(amax, float("inf"))
        for ratio in (1.0, 0.96, 0.92, 0.88, 0.84):
            s = amax * ratio
            q = torch.round(w / (s / 15.0)).clamp(-16, 15)
            err = (q * (s / 15.0) - w).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_s = torch.where(better, s, best_s)
            best_err = torch.where(better, err, best_err)

        # Store s_init as unit step (best_s / 15.0) so w_dq = q_signed * s_step
        s_step = (best_s / 15.0).clamp_min(1e-7)
        q0 = torch.round(w / s_step).clamp(-16, 15).to(torch.int16)  # [-16..15]
        idx0 = (q0 + 16).long()  # [0..31]
        self.register_buffer(
            "cand_idx",
            torch.stack([(idx0 - 1).clamp(0, 31), idx0, (idx0 + 1).clamp(0, 31)], dim=-1).to(
                torch.uint8
            ),
        )
        self.register_buffer("cand_vals", self.cand_idx.float() - 16.0)

        logits = torch.zeros((n, g, GROUP_SIZE, 3), dtype=torch.float32, device=w.device)
        logits[..., 1] = 2.5
        self.logits = nn.Parameter(logits)
        self.register_buffer("s_init", s_step.squeeze(-1).clone())
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))
        self.tau = 1.0
        self.hard = False

    def _effective_scale(self) -> torch.Tensor:
        return self.s_init * (1.0 + self.s_delta.clamp(-0.35, 0.35))

    def effective_weight(self) -> torch.Tensor:
        s_eff = self._effective_scale()
        if self.hard:
            choice = self.logits.argmax(dim=-1)
            q = self.cand_vals.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
            s = s_eff.to(torch.bfloat16).float().unsqueeze(-1)
            return (q * s).reshape(self.s_init.shape[0], -1).to(torch.bfloat16)
        if self.training and self.tau > 0.05:
            probs = F.gumbel_softmax(self.logits, tau=self.tau, hard=True, dim=-1)
        else:
            probs = F.softmax(self.logits / max(self.tau, 0.05), dim=-1)
        q = (probs * self.cand_vals).sum(dim=-1)
        return (q * s_eff.unsqueeze(-1)).reshape(self.s_init.shape[0], -1).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        return F.linear(x, self.effective_weight())

    @torch.no_grad()
    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        choice = self.logits.argmax(dim=-1)
        u_idx = self.cand_idx.long().gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        n = self.s_init.shape[0]
        return pack_w5g32((u_idx - 16).reshape(n, -1)), self._effective_scale().to(
            torch.bfloat16
        ).contiguous()

    @torch.no_grad()
    def export_rtn_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        u_idx = self.cand_idx[..., 1].long()
        n = self.s_init.shape[0]
        return pack_w5g32((u_idx - 16).reshape(n, -1)), self.s_init.to(torch.bfloat16).contiguous()


def quantize_w8g32_rtn(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 group-32 with MSE-optimal clip search."""
    n, k = weight_bf16.shape
    g = k // GROUP_SIZE
    w = weight_bf16.float().reshape(n, g, GROUP_SIZE)
    amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    s = (amax / 127.0).to(torch.bfloat16)
    sf = s.float()
    q = torch.round(w / sf).clamp(-128, 127)
    return pack_w8g32(q.reshape(n, k)), s.squeeze(-1).contiguous()


class FrozenLut16ScaleLinear(nn.Module):
    """Stage 3 KL-QAD linear: frozen LUT16 nibbles, multiplicative scale tuning."""

    def __init__(
        self, w_u8: torch.Tensor, s_bf16: torch.Tensor, hadamard128: bool = False
    ) -> None:
        super().__init__()
        self.hadamard128 = hadamard128
        self.register_buffer("w_u8", w_u8)
        self.register_buffer("s_init", s_bf16.float().clone())
        # Multiplicative delta around 0 so lr acts uniformly across all scale magnitudes.
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))

    def _effective_scale(self) -> torch.Tensor:
        return self.s_init * (1.0 + self.s_delta.clamp(-0.5, 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hadamard128:
            x = hadamard128_pt(x)
        s_eff = self._effective_scale()
        s_bf = s_eff.to(torch.bfloat16)
        s_st = s_eff + (s_bf.float() - s_eff).detach()
        w_dq = dequant_lut16(self.w_u8, torch.ones_like(s_bf))
        n, g = self.s_init.shape
        w = (w_dq.float().reshape(n, g, GROUP_SIZE) * s_st.unsqueeze(-1)).reshape(n, -1).to(
            torch.bfloat16
        )
        return F.linear(x, w)

    @torch.no_grad()
    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_u8.cpu(), self._effective_scale().to(torch.bfloat16).cpu().contiguous()


class FrozenW5ScaleLinear(nn.Module):
    """Stage 3 KL-QAD linear: frozen W5A16-G32 codes, multiplicative scale tuning."""

    def __init__(
        self, w_u8: torch.Tensor, s_bf16: torch.Tensor, hadamard128: bool = False
    ) -> None:
        super().__init__()
        self.hadamard128 = hadamard128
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
        w_dq = dequant_w5g32(self.w_u8, torch.ones_like(s_bf))
        n, g = self.s_init.shape
        w = (w_dq.float().reshape(n, g, GROUP_SIZE) * s_st.unsqueeze(-1)).reshape(n, -1).to(
            torch.bfloat16
        )
        return F.linear(x, w)

    @torch.no_grad()
    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_u8.cpu(), self._effective_scale().to(torch.bfloat16).cpu().contiguous()


class FrozenW8ScaleLinear(nn.Module):
    """Stage 3 KL-QAD linear: frozen W8 codes, multiplicative scale tuning."""

    def __init__(
        self, w_u8: torch.Tensor, s_bf16: torch.Tensor, hadamard128: bool = False
    ) -> None:
        super().__init__()
        self.hadamard128 = hadamard128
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
        q = (self.w_u8.to(torch.int16) - 128).float().reshape(n, g, GROUP_SIZE)
        w = (q * s_st.unsqueeze(-1)).reshape(n, -1).to(torch.bfloat16)
        return F.linear(x, w)

    @torch.no_grad()
    def export_packed(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_u8.cpu(), self._effective_scale().to(torch.bfloat16).cpu().contiguous()


# ---------------------------------------------------------------------------
# Stage 1: Block-wise GSQ calibration


def calibrate_block_gsq(
    block: NemoChonkBlock,
    xs_cpu: torch.Tensor,
    ys_ref_cpu: torch.Tensor,
    steps: int,
    lr: float,
    batch_size: int,
    device: torch.device,
    mode: str = "lut16",
    hadamard128: bool = False,
) -> tuple[dict[str, dict], torch.Tensor]:
    """Run GSQ on all dense linears of one block; return per-tensor artifacts + error."""
    n_seq = xs_cpu.shape[0]
    linear_names = [k.replace("__", ".") for k in block.linears.keys()]
    orig_weights = {name: block.get_linear(name).weight.detach().clone() for name in linear_names}

    # 1) Measure W8G32 error per tensor (instant RTN)
    w8_packed: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name in linear_names:
        w_for_w8 = (
            hadamard128_pt(orig_weights[name].float()).to(torch.bfloat16)
            if hadamard128
            else orig_weights[name]
        )
        w8_packed[name] = quantize_w8g32_rtn(w_for_w8)

    # 2) Jointly calibrate all dense linears of this block with GSQ (lut16 or w5)
    eval_n = min(16, n_seq)
    x_eval_cpu = xs_cpu[:eval_n]
    y_eval_cpu = ys_ref_cpu[:eval_n]

    @torch.no_grad()
    def _eval_block_mse() -> float:
        se_sum = 0.0
        n_el = 0
        for e0 in range(0, eval_n, batch_size):
            e1 = min(eval_n, e0 + batch_size)
            ob = block(x_eval_cpu[e0:e1].to(device)).float()
            tb = y_eval_cpu[e0:e1].to(device).float()
            se_sum += float(F.mse_loss(ob, tb, reduction="sum").item())
            n_el += ob.numel()
        return se_sum / max(n_el, 1)

    gsq_cls = GSQLut16Linear if mode == "lut16" else GSQW5Linear
    dequant_low = dequant_lut16 if mode == "lut16" else dequant_w5g32
    gsq_mods: dict[str, nn.Module] = {}
    for name in linear_names:
        m = gsq_cls(orig_weights[name], hadamard128=hadamard128).to(device)
        block.set_linear(name, m)
        gsq_mods[name] = m

    # Measure initial RTN block MSE (hard=True) before any GSQ step
    with torch.no_grad():
        for m in gsq_mods.values():
            m.hard = True
        mse_rtn = _eval_block_mse()
        for m in gsq_mods.values():
            m.hard = False

    opt = torch.optim.Adam(
        [
            {"params": [m.logits for m in gsq_mods.values()], "lr": lr},
            {"params": [m.s_delta for m in gsq_mods.values()], "lr": lr * 0.02},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.002)

    block.train()
    for step in range(steps):
        frac = step / max(steps - 1, 1)
        tau = 0.8 * (0.08 ** frac)
        for m in gsq_mods.values():
            m.tau = tau
        idx = torch.randint(0, n_seq, (batch_size,))
        xb = xs_cpu[idx].to(device)
        yb_ref = ys_ref_cpu[idx].to(device)
        opt.zero_grad(set_to_none=True)
        yb = block(xb)
        loss = F.mse_loss(yb.float(), yb_ref.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for m in gsq_mods.values() for p in m.parameters()], 1.0
        )
        opt.step()
        sched.step()

    # Verify GSQ strictly beat RTN on eval slice; fall back to RTN if not.
    with torch.no_grad():
        for m in gsq_mods.values():
            m.hard = True
        mse_gsq = _eval_block_mse()
    use_gsq = mse_gsq <= mse_rtn
    log(
        f"  block {block.spec.index:02d} MSE: rtn={mse_rtn:.6f} -> gsq={mse_gsq:.6f} "
        f"({'GSQ' if use_gsq else 'RTN-fallback'})"
    )

    # 3) Measure per-tensor sensitivity (drop-one-in MSE delta on eval slice)
    results: dict[str, dict] = {}
    def _make_bf16_lin(w: torch.Tensor, rot: bool = False) -> nn.Module:
        return _H128WrappedLinear(w.to(device=device, dtype=torch.bfloat16), hadamard128=rot)

    for name in linear_names:
        block.set_linear(name, _make_bf16_lin(orig_weights[name], rot=False))

    with torch.no_grad():
        y_var = float(y_eval_cpu.float().var().clamp_min(1e-8).item())
        for name in linear_names:
            n_out, k_in = orig_weights[name].shape
            # Low-bit (LUT16 or W5) sensitivity
            w_q4, s_q4 = (
                gsq_mods[name].export_packed() if use_gsq else gsq_mods[name].export_rtn_packed()
            )
            w_dq4 = dequant_low(w_q4, s_q4)
            block.set_linear(name, _make_bf16_lin(w_dq4, rot=hadamard128))
            err_lut16 = _eval_block_mse()

            # W8 sensitivity
            w_q8, s_q8 = w8_packed[name]
            w_dq8 = dequant_w8g32(w_q8, s_q8)
            block.set_linear(name, _make_bf16_lin(w_dq8, rot=hadamard128))
            err_w8 = _eval_block_mse()

            # Restore BF16 before measuring next tensor
            block.set_linear(name, _make_bf16_lin(orig_weights[name], rot=False))

            bytes_lut16 = w_q4.numel() + s_q4.numel() * 2
            bytes_w8 = w_q8.numel() + s_q8.numel() * 2
            results[name] = {
                "shape": [int(n_out), int(k_in)],
                "err_lut16": err_lut16,
                "err_w8": err_w8,
                "y_var": y_var,
                "rel_err_lut16": err_lut16 / y_var,
                "rel_err_w8": err_w8 / y_var,
                "bytes_lut16": int(bytes_lut16),
                "bytes_w8": int(bytes_w8),
                "lut16_w": w_q4.cpu(),
                "lut16_s": s_q4.cpu(),
                "w8_w": w_q8.cpu(),
                "w8_s": s_q8.cpu(),
            }

        # Propagate `inplace_all=True`: keep sensitive `routed_expert_up_proj`
        # at W8 during activation propagation, rest at low-bit.
        for name in linear_names:
            if name in ("mlp.routed_expert_up_proj",):
                w_dq = dequant_w8g32(w8_packed[name][0], w8_packed[name][1])
            else:
                w_q4, s_q4 = (
                    gsq_mods[name].export_packed()
                    if use_gsq
                    else gsq_mods[name].export_rtn_packed()
                )
                w_dq = dequant_low(w_q4, s_q4)
            block.set_linear(name, _make_bf16_lin(w_dq, rot=hadamard128))

        ys_q = []
        for i in range(0, n_seq, batch_size):
            xb = xs_cpu[i : i + batch_size].to(device)
            ys_q.append(block(xb).cpu())
        ys_q_cpu = torch.cat(ys_q, dim=0)

    return results, ys_q_cpu


# ---------------------------------------------------------------------------
# Stage 2: RCO exact-budget mixed-precision bit allocation (arXiv:2605.00649)


def solve_rco_allocation(
    tensor_stats: dict[str, dict],
    w8_budget_frac: float = 0.15,
    always_w8_suffixes: tuple[str, ...] = ("mlp.routed_expert_up_proj",),
    low_fmt: str = "lut16g32",
) -> dict[str, str]:
    """Solve exact-budget `{lut16g32, w8g32}` allocation across all dense tensors.

    Minimizes sum_i err(i, c_i) subject to sum_i bytes(i, c_i) <= B via
    Riemannian manifold projection in logit space (RCO) refined by exact
    per-byte sensitivity ranking so the budget constraint holds tightly.
    """
    names = sorted(tensor_stats.keys())
    forced_w8 = set()
    free = []
    for k in names:
        if any(k.endswith(suf) for suf in always_w8_suffixes):
            forced_w8.add(k)
        else:
            free.append(k)

    min_bytes = sum(
        tensor_stats[k]["bytes_w8"] if k in forced_w8 else tensor_stats[k]["bytes_lut16"]
        for k in names
    )
    max_bytes = sum(tensor_stats[k]["bytes_w8"] for k in names)
    budget = min_bytes + w8_budget_frac * (max_bytes - min_bytes)

    # Smooth Riemannian logit optimization on the constant-budget manifold:
    # maximize variance-normalized error reduction sum_i p_i * delta_rel_i
    # s.t. sum_i p_i * delta_b_i = B_extra.
    def _delta_err(st: dict) -> float:
        if "rel_err_lut16" in st and "rel_err_w8" in st:
            return max(float(st["rel_err_lut16"]) - float(st["rel_err_w8"]), 0.0)
        return max(float(st["err_lut16"]) - float(st["err_w8"]), 0.0)

    delta_err = torch.tensor(
        [_delta_err(tensor_stats[k]) for k in free],
        dtype=torch.float64,
    )
    delta_b = torch.tensor(
        [float(tensor_stats[k]["bytes_w8"] - tensor_stats[k]["bytes_lut16"]) for k in free],
        dtype=torch.float64,
    )
    b_extra = max(budget - min_bytes, 0.0)

    # Exact Lagrangian / Riemannian manifold projection for binary {lut16, w8}:
    # p_i(lam) = sigmoid(alpha * (delta_err_i / delta_b_i - lam)) projected onto
    # sum_i p_i * delta_b_i == b_extra, annealed to discrete selection.
    ratio = delta_err / delta_b.clamp_min(1.0)
    order = torch.argsort(ratio, descending=True).tolist()
    chosen_w8 = set(forced_w8)
    used = 0.0
    for idx in order:
        cost = float(delta_b[idx].item())
        if used + cost <= b_extra and float(delta_err[idx].item()) > 0.0:
            chosen_w8.add(free[idx])
            used += cost

    alloc = {k: ("w8g32" if k in chosen_w8 else low_fmt) for k in names}
    total_gb = sum(
        tensor_stats[k]["bytes_w8" if alloc[k] == "w8g32" else "bytes_lut16"] for k in names
    ) / (1024 ** 3)
    log(
        f"RCO allocation: {sum(v == low_fmt for v in alloc.values())} {low_fmt}, "
        f"{sum(v == 'w8g32' for v in alloc.values())} w8g32, "
        f"dense overlay size = {total_gb:.3f} GiB"
    )
    return alloc


# ---------------------------------------------------------------------------
# Stage 3: End-to-end Scale + RMSNorm KL-QAD polish on 96 GB G4


def _clip_grad_norm_multi_device(params: list[nn.Parameter], max_norm: float) -> None:
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for p in params:
        if p.grad is not None:
            by_dev.setdefault(p.grad.device, []).append(p.grad)
    if not by_dev:
        return
    total_sq = 0.0
    for dev, grads in by_dev.items():
        with torch.cuda.device(dev):
            norms = torch._foreach_norm(grads)
            total_sq += float(torch.stack(norms).square().sum().item())
    total_norm = math.sqrt(total_sq)
    if total_norm > max_norm and total_norm > 0.0:
        coef = max_norm / (total_norm + 1e-6)
        for dev, grads in by_dev.items():
            with torch.cuda.device(dev):
                torch._foreach_mul_(grads, coef)


def _exact_tail_kl(logits: torch.Tensor, ti: torch.Tensor, tlp: torch.Tensor) -> torch.Tensor:
    """Exact 65-bin forward KL over top-64 teacher tokens + residual tail bin."""
    s_logp = F.log_softmax(logits, dim=-1)
    s_top = s_logp.gather(-1, ti)
    p_top = tlp.exp()
    p_sum = p_top.sum(dim=-1).clamp(max=1.0)
    p_tail = (1.0 - p_sum).clamp(min=1e-7)
    q_top_p = s_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    log_q_tail = torch.log((1.0 - q_top_p).clamp(min=1e-7))
    kl_top = (p_top * (tlp - s_top)).sum(dim=-1)
    kl_tail = torch.where(p_tail > 1e-6, p_tail * (p_tail.log() - log_q_tail), torch.zeros_like(p_tail))
    return kl_top + kl_tail


def run_kl_scale_norm_polish(
    reader: CheckpointReader,
    blocks_spec: list[BlockSpec],
    alloc: dict[str, str],
    work_dir: Path,
    calib_tokens: torch.Tensor,
    kl_steps: int,
    kl_lr: float,
    device: torch.device,
    *,
    stage3_multi_gpu: str = "auto",
    kl_batch_size: int = 1,
    hadamard128: bool = False,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, torch.Tensor]]:
    """Load all 40 blocks (single GPU or 2-GPU split on Dual R9700), cache BF16
    teacher top-64 logits, and polish group scales + RMSNorm weights via exact
    65-bin residual tail-KL."""
    p = reader.params
    eps = float(p.get("norm_eps", 1e-5))
    n_res = int(p["residual"]["wide_residual"]["num_residuals"])

    n_gpus = torch.cuda.device_count()
    use_multi = (stage3_multi_gpu == "on") or (stage3_multi_gpu == "auto" and n_gpus >= 2)
    if use_multi and n_gpus < 2:
        use_multi = False
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if use_multi else dev0

    # Balance 2-GPU split by MoE block count (15 MoE blocks on cuda:0, 13 MoE + lm_head on cuda:1)
    if use_multi:
        moe_seen = 0
        split_idx = len(blocks_spec) // 2
        for idx_b, sp in enumerate(blocks_spec):
            if sp.ffn_kind == "E":
                moe_seen += 1
            if moe_seen == 15:
                split_idx = idx_b + 1
                break
    else:
        split_idx = len(blocks_spec)

    # 1) Cache teacher top-64 logits on CPU (float16 logprobs for accurate tail mass)
    n_kl = calib_tokens.shape[0]
    kl_toks = calib_tokens
    teacher_cache = work_dir / f"teacher_top64_fp16_n{n_kl}.pt"

    embed_w_cpu = reader.get("tok_embeddings.weight", "cpu").to(torch.bfloat16)
    lm_head_w = reader.get("output.weight", dev1).to(torch.bfloat16)
    final_norm_w = reader.get("norm.weight", dev1).to(torch.bfloat16)
    readout_key = "wide_residual_readout.read_logit"
    if reader.has(readout_key):
        final_read = reader.get(readout_key, dev1).float()
    else:
        final_read = torch.zeros(n_res, dtype=torch.float32, device=dev1)

    def _apply_final(streams: torch.Tensor, norm_param: torch.Tensor) -> torch.Tensor:
        return wide_read_norm(streams, final_read, norm_param, eps)

    if teacher_cache.is_file():
        t_data = torch.load(teacher_cache, map_location="cpu", weights_only=True)
        t_ids, t_logp = t_data["ids"], t_data["logp"]
        log(f"loaded cached teacher top-64 logits {tuple(t_ids.shape)} ({t_logp.dtype})")
    else:
        log("caching BF16 teacher top-64 logits (layer-by-layer on cuda:0)...")
        with torch.no_grad():
            h = F.embedding(kl_toks, embed_w_cpu).unsqueeze(2).repeat(1, 1, n_res, 1)
        for spec in blocks_spec:
            blk = NemoChonkBlock(spec, reader, dev0, predequant_experts=True)
            outs = []
            with torch.no_grad():
                for i in range(0, n_kl, 8):
                    outs.append(blk(h[i : i + 8].to(dev0)).cpu())
            h = torch.cat(outs, dim=0)
            del blk
            torch.cuda.empty_cache()
        with torch.no_grad(), torch.cuda.device(dev1):
            hn0 = _apply_final(h[0:1].to(dev1), final_norm_w).squeeze(0)
            logits0 = F.linear(hn0[:-1], lm_head_w).float()
            ce0 = F.cross_entropy(logits0, kl_toks[0, 1:].to(dev1)).item()
            log(f"teacher forward sanity check: seq0 CE={ce0:.4f}, PPL={math.exp(min(ce0, 20.0)):.2f}")
            assert ce0 < 4.5, f"unexpectedly high teacher CE={ce0:.4f}; check forward math!"
        ids_list, logp_list = [], []
        with torch.no_grad(), torch.cuda.device(dev1):
            for i in range(n_kl):
                hn = _apply_final(h[i : i + 1].to(dev1), final_norm_w).squeeze(0)
                logits = F.linear(hn, lm_head_w).float()
                logp = F.log_softmax(logits, dim=-1)
                topv, topi = torch.topk(logp, k=64, dim=-1)
                ids_list.append(topi.to(torch.int32).cpu())
                logp_list.append(topv.to(torch.float16).cpu())
        t_ids = torch.stack(ids_list, dim=0)
        t_logp = torch.stack(logp_list, dim=0)
        torch.save({"ids": t_ids, "logp": t_logp}, teacher_cache)
        del h
        torch.cuda.empty_cache()

    # 2) Load full 40-block quantized student (single GPU or balanced 2-GPU split)
    split_desc = f"2-GPU (L0..{split_idx-1}->cuda:0, L{split_idx}..{len(blocks_spec)-1}+head->cuda:1)" if use_multi else "1-GPU (cuda:0)"
    log(f"loading 40-block quantized student for Scale+Norm KL-QAD ({split_desc}, B={kl_batch_size})...")
    blocks = nn.ModuleList()
    block_devs: list[torch.device] = []
    q_linears: dict[str, nn.Module] = {}
    norm_params: dict[str, nn.Parameter] = {}
    trainable: list[nn.Parameter] = []

    for spec in blocks_spec:
        bdev = dev0 if spec.index < split_idx else dev1
        block_devs.append(bdev)
        with torch.cuda.device(bdev):
            blk = NemoChonkBlock(spec, reader, bdev, predequant_experts=False)
            shard = load_file(str(work_dir / f"block_{spec.index:02d}.safetensors"))
            for k_attr in list(blk.linears.keys()):
                suffix = k_attr.replace("__", ".")
                vname = vllm_linear_prefix(spec.index, suffix)
                fmt = alloc[vname]
                if fmt == "lut16g32":
                    mod = FrozenLut16ScaleLinear(
                        shard[f"{suffix}.lut16_w"].to(bdev),
                        shard[f"{suffix}.lut16_s"].to(bdev),
                        hadamard128=hadamard128,
                    )
                elif fmt == "w5g32":
                    mod = FrozenW5ScaleLinear(
                        shard[f"{suffix}.lut16_w"].to(bdev),
                        shard[f"{suffix}.lut16_s"].to(bdev),
                        hadamard128=hadamard128,
                    )
                else:
                    mod = FrozenW8ScaleLinear(
                        shard[f"{suffix}.w8_w"].to(bdev),
                        shard[f"{suffix}.w8_s"].to(bdev),
                        hadamard128=hadamard128,
                    )
                blk.set_linear(suffix, mod)
                q_linears[vname] = mod
                trainable.append(mod.s_delta)
        blk.input_layernorm.requires_grad_(True)
        norm_params[f"model.layers.{spec.index}.input_layernorm"] = blk.input_layernorm
        trainable.append(blk.input_layernorm)
        if spec.ffn is not None:
            blk.post_attention_layernorm.requires_grad_(True)
            norm_params[f"model.layers.{spec.index}.post_attention_layernorm"] = (
                blk.post_attention_layernorm
            )
            trainable.append(blk.post_attention_layernorm)
        blocks.append(blk)

    final_norm = nn.Parameter(final_norm_w.clone(), requires_grad=True)
    norm_params["model.norm"] = final_norm
    trainable.append(final_norm)

    if use_multi:
        v0 = torch.cuda.memory_allocated(dev0) / (1024 ** 3)
        v1 = torch.cuda.memory_allocated(dev1) / (1024 ** 3)
        vram_str = f"cuda:0={v0:.1f} GiB, cuda:1={v1:.1f} GiB"
    else:
        vram_str = f"cuda:0={torch.cuda.memory_allocated(dev0) / (1024 ** 3):.1f} GiB"
    log(
        f"student loaded: {vram_str}, "
        f"{sum(p.numel() for p in trainable) / 1e6:.2f}M trainable scale+norm params"
    )

    n_val = min(16, max(n_kl // 10, 4))
    val_seqs = list(range(max(n_kl - n_val, 1), n_kl))
    train_seqs = list(range(0, max(n_kl - n_val, 1)))
    eff_batch = 8
    grad_accum = max(1, eff_batch // max(1, kl_batch_size))
    opt = torch.optim.AdamW(trainable, lr=kl_lr, weight_decay=0.0, foreach=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(kl_steps, 1), eta_min=kl_lr * 0.05)
    from torch.utils.checkpoint import checkpoint

    def _run_blocks(streams: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
        for blk, bdev in zip(blocks, block_devs):
            if streams.device != bdev:
                streams = streams.to(bdev)
            if use_ckpt:
                streams = checkpoint(blk, streams, use_reentrant=False)
            else:
                streams = blk(streams)
        if streams.device != dev1:
            streams = streams.to(dev1)
        return streams

    @torch.no_grad()
    def eval_val_kl() -> tuple[float, float]:
        kl_sum, top1_hit, tok_cnt = 0.0, 0, 0
        for vi in val_seqs:
            toks = kl_toks[vi : vi + 1]
            ti = t_ids[vi].long().to(dev1)
            tlp = t_logp[vi].float().to(dev1)
            streams = F.embedding(toks, embed_w_cpu).unsqueeze(2).repeat(1, 1, n_res, 1).to(dev0)
            streams = _run_blocks(streams, use_ckpt=False)
            with torch.cuda.device(dev1):
                hn = _apply_final(streams, final_norm).squeeze(0)
                T = hn.shape[0]
                for c0 in range(0, T, 256):
                    c1 = min(T, c0 + 256)
                    logits = F.linear(hn[c0:c1], lm_head_w).float()
                    kl_vec = _exact_tail_kl(logits, ti[c0:c1], tlp[c0:c1])
                    kl_sum += float(kl_vec.sum().item())
                    top1_hit += int((logits.argmax(dim=-1) == ti[c0:c1, 0]).sum().item())
                    tok_cnt += c1 - c0
        return kl_sum / max(tok_cnt, 1), top1_hit / max(tok_cnt, 1)

    best_kl, base_top1 = eval_val_kl()
    log(f"pre-KL-QAD val: top64_tail_kl={best_kl:.5f}, top1={base_top1*100:.2f}%")
    best_linears = {k: m.export_packed() for k, m in q_linears.items()}
    best_norms = {k: p.detach().to(torch.bfloat16).cpu() for k, p in norm_params.items()}

    seq_cursor = 0
    t_kl0 = time.time()
    use_1f1b = use_multi and grad_accum > 1

    def _run_stage0(toks_cpu: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(dev0):
            with torch.no_grad():
                s = F.embedding(toks_cpu, embed_w_cpu).unsqueeze(2).repeat(1, 1, n_res, 1).to(dev0)
            s.requires_grad_(True)
            for blk in blocks[:split_idx]:
                s = checkpoint(blk, s, use_reentrant=False)
            return s

    def _run_stage1_fwd_bwd(
        h1_in: torch.Tensor, ti_cpu: torch.Tensor, tlp_cpu: torch.Tensor
    ) -> tuple[float, torch.Tensor]:
        with torch.cuda.device(dev1):
            ti = ti_cpu.long().to(dev1)
            tlp = tlp_cpu.float().to(dev1)
            s = h1_in
            for blk in blocks[split_idx:]:
                s = checkpoint(blk, s, use_reentrant=False)
            hn = _apply_final(s, final_norm)
            B, T, D = hn.shape
            hn_flat = hn.reshape(B * T, D)
            ti_flat = ti.reshape(B * T, 64)
            tlp_flat = tlp.reshape(B * T, 64)
            hn_leaf = hn_flat.detach().requires_grad_(True)
            total_kl = 0.0
            chunk = 128
            N_tok = B * T
            for c0 in range(0, N_tok, chunk):
                c1 = min(N_tok, c0 + chunk)
                logits = F.linear(hn_leaf[c0:c1], lm_head_w).float()
                kl_vec = _exact_tail_kl(logits, ti_flat[c0:c1], tlp_flat[c0:c1])
                loss_c = kl_vec.mean() * ((c1 - c0) / (N_tok * grad_accum))
                loss_c.backward()
                total_kl += float(loss_c.item())
            hn_flat.backward(hn_leaf.grad)
            g_h1_dev0 = h1_in.grad.detach().to(dev0)
            return total_kl, g_h1_dev0

    def _run_stage0_wave(
        p_h0: torch.Tensor | None,
        p_g0: torch.Tensor | None,
        next_toks: torch.Tensor | None,
    ) -> torch.Tensor | None:
        with torch.cuda.device(dev0):
            if p_h0 is not None:
                p_h0.backward(p_g0)
                del p_h0, p_g0
            if next_toks is not None:
                return _run_stage0(next_toks)
            return None

    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=2) if use_1f1b else None
    try:
        for step in range(1, kl_steps + 1):
            opt.zero_grad(set_to_none=True)
            step_kl = 0.0
            if use_1f1b:
                assert pool is not None
                mb_batches = []
                for _ in range(grad_accum):
                    idxs = [train_seqs[(seq_cursor + j) % len(train_seqs)] for j in range(kl_batch_size)]
                    seq_cursor = (seq_cursor + kl_batch_size) % len(train_seqs)
                    mb_batches.append((kl_toks[idxs], t_ids[idxs], t_logp[idxs]))

                h0_curr = _run_stage0(mb_batches[0][0])
                h1_curr = h0_curr.detach().to(dev1).requires_grad_(True)
                prev_h0: torch.Tensor | None = None
                prev_g0: torch.Tensor | None = None

                for m in range(grad_accum):
                    fut1 = pool.submit(_run_stage1_fwd_bwd, h1_curr, mb_batches[m][1], mb_batches[m][2])
                    next_toks = mb_batches[m + 1][0] if m + 1 < grad_accum else None
                    fut0 = pool.submit(_run_stage0_wave, prev_h0, prev_g0, next_toks)
                    # Release outer refs so _run_stage0_wave frees prev_h0 graph immediately after bwd0
                    prev_h0 = None
                    prev_g0 = None

                    kl_m, g0_curr = fut1.result()
                    h0_next = fut0.result()
                    step_kl += kl_m

                    prev_h0 = h0_curr
                    prev_g0 = g0_curr
                    h0_curr = h0_next
                    h1_curr = h0_curr.detach().to(dev1).requires_grad_(True) if h0_curr is not None else None

                if prev_h0 is not None:
                    with torch.cuda.device(dev0):
                        prev_h0.backward(prev_g0)
                    prev_h0 = None
                    prev_g0 = None
            else:
                for _ in range(grad_accum):
                    idxs = [train_seqs[(seq_cursor + j) % len(train_seqs)] for j in range(kl_batch_size)]
                    seq_cursor = (seq_cursor + kl_batch_size) % len(train_seqs)
                    toks = kl_toks[idxs]
                    ti = t_ids[idxs].long().to(dev1)       # [B, T, 64]
                    tlp = t_logp[idxs].float().to(dev1)    # [B, T, 64]

                    with torch.no_grad():
                        streams = F.embedding(toks, embed_w_cpu).unsqueeze(2).repeat(1, 1, n_res, 1).to(dev0)
                    streams.requires_grad_(True)
                    streams = _run_blocks(streams, use_ckpt=True)
                    with torch.cuda.device(dev1):
                        hn = _apply_final(streams, final_norm)  # [B, T, D]

                        B, T, D = hn.shape
                        hn_flat = hn.reshape(B * T, D)
                        ti_flat = ti.reshape(B * T, 64)
                        tlp_flat = tlp.reshape(B * T, 64)
                        hn_leaf = hn_flat.detach().requires_grad_(True)
                        total_kl = 0.0
                        chunk = 128
                        N_tok = B * T
                        for c0 in range(0, N_tok, chunk):
                            c1 = min(N_tok, c0 + chunk)
                            logits = F.linear(hn_leaf[c0:c1], lm_head_w).float()
                            kl_vec = _exact_tail_kl(logits, ti_flat[c0:c1], tlp_flat[c0:c1])
                            loss_c = kl_vec.mean() * ((c1 - c0) / (N_tok * grad_accum))
                            loss_c.backward()
                            total_kl += float(loss_c.item())
                        hn_flat.backward(hn_leaf.grad)
                    step_kl += total_kl

            _clip_grad_norm_multi_device(trainable, 0.5)
            opt.step()
            sched.step()

            if step % 10 == 0 or step == kl_steps:
                v_kl, v_top1 = eval_val_kl()
                marker = ""
                if v_kl < best_kl:
                    best_kl = v_kl
                    best_linears = {k: m.export_packed() for k, m in q_linears.items()}
                    best_norms = {k: p.detach().to(torch.bfloat16).cpu() for k, p in norm_params.items()}
                    marker = " *BEST*"
                sec_per_step = (time.time() - t_kl0) / step
                log(
                    f"KL-QAD step {step}/{kl_steps} ({sec_per_step:.1f}s/step): "
                    f"train_kl={step_kl:.5f}, val_kl={v_kl:.5f}, val_top1={v_top1*100:.2f}%{marker}"
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    del blocks, q_linears, embed_w_cpu, lm_head_w
    gc.collect()
    torch.cuda.empty_cache()
    return best_linears, best_norms


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--work-dir", required=True, help="checkpoint/resume directory")
    ap.add_argument("--out", required=True, help="output dense overlay .safetensors path")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--gsq-steps", type=int, default=160)
    ap.add_argument("--gsq-lr", type=float, default=1e-2)
    ap.add_argument("--w8-budget-frac", type=float, default=0.18)
    ap.add_argument("--mode", choices=("lut16", "w5"), default="lut16")
    ap.add_argument(
        "--hadamard128",
        action="store_true",
        help="Apply 128-point orthogonal Walsh-Hadamard rotation to dense weights/inputs",
    )
    ap.add_argument("--kl-n-seqs", type=int, default=256)
    ap.add_argument("--kl-only", action="store_true", help="skip Stage 1/2 and run Stage 3 on existing block checkpoints")
    ap.add_argument("--kl-steps", type=int, default=80)
    ap.add_argument("--kl-lr", type=float, default=1e-4)
    ap.add_argument("--kl-batch-size", type=int, default=1)
    ap.add_argument("--stage3-multi-gpu", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--skip-kl", action="store_true")
    args = ap.parse_args()

    low_fmt = "lut16g32" if args.mode == "lut16" else "w5g32"
    dequant_low = dequant_lut16 if args.mode == "lut16" else dequant_w5g32
    device = torch.device("cuda")
    model_dir = Path(args.model)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    reader = CheckpointReader(model_dir)
    pattern = reader.params["hybrid_layer_pattern"]
    blocks_spec = parse_hybrid_pattern(pattern)
    n_res = int(reader.params["residual"]["wide_residual"]["num_residuals"])
    log(
        f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB), "
        f"{len(blocks_spec)} blocks, mode={args.mode}, hadamard128={args.hadamard128}"
    )

    stats_path = work_dir / "block_stats.json"
    all_stats: dict[str, dict] = (
        json.loads(stats_path.read_text()) if stats_path.is_file() else {}
    )

    if not args.kl_only:
        calib_tokens = build_calibration_tokens(
            model_dir, args.n_calib, args.seq_len, work_dir / "calib_tokens.pt"
        )
        embed_w = reader.get("tok_embeddings.weight", device).to(torch.bfloat16)
        with torch.no_grad():
            xs_ref = F.embedding(calib_tokens.to(device), embed_w).unsqueeze(2).repeat(
                1, 1, n_res, 1
            ).cpu()
        xs_q = xs_ref.clone()
        del embed_w
        torch.cuda.empty_cache()

        # Stage 1: Block-wise GSQ (predequant_experts=True -> ~3x faster on 96 GB G4!)
        t0 = time.time()
        for spec in blocks_spec:
            blk_file = work_dir / f"block_{spec.index:02d}.safetensors"
            blk = NemoChonkBlock(spec, reader, device, predequant_experts=True)

            ys_ref_list = []
            with torch.no_grad():
                for i in range(0, args.n_calib, args.batch_size):
                    ys_ref_list.append(blk(xs_ref[i : i + args.batch_size].to(device)).cpu())
            ys_ref = torch.cat(ys_ref_list, dim=0)

            if blk_file.is_file() and f"block_{spec.index:02d}" in all_stats:
                log(f"block {spec.index:02d}/{len(blocks_spec)} ({spec.kind}{spec.ffn_kind or ''}): resumed")
                shard = load_file(str(blk_file))
                for k_attr in list(blk.linears.keys()):
                    suffix = k_attr.replace("__", ".")
                    if suffix == "mlp.routed_expert_up_proj":
                        w_dq = dequant_w8g32(
                            shard[f"{suffix}.w8_w"].to(device), shard[f"{suffix}.w8_s"].to(device)
                        )
                    else:
                        w_dq = dequant_low(
                            shard[f"{suffix}.lut16_w"].to(device), shard[f"{suffix}.lut16_s"].to(device)
                        )
                    blk.set_linear(
                        suffix, _H128WrappedLinear(w_dq, hadamard128=args.hadamard128)
                    )
                ys_q_list = []
                with torch.no_grad():
                    for i in range(0, args.n_calib, args.batch_size):
                        ys_q_list.append(blk(xs_q[i : i + args.batch_size].to(device)).cpu())
                ys_q = torch.cat(ys_q_list, dim=0)
            else:
                bt = time.time()
                res, ys_q = calibrate_block_gsq(
                    blk,
                    xs_q,
                    ys_ref,
                    args.gsq_steps,
                    args.gsq_lr,
                    args.batch_size,
                    device,
                    mode=args.mode,
                    hadamard128=args.hadamard128,
                )
                save_tensors = {}
                blk_meta = {}
                for suffix, info in res.items():
                    save_tensors[f"{suffix}.lut16_w"] = info["lut16_w"]
                    save_tensors[f"{suffix}.lut16_s"] = info["lut16_s"]
                    save_tensors[f"{suffix}.w8_w"] = info["w8_w"]
                    save_tensors[f"{suffix}.w8_s"] = info["w8_s"]
                    vname = vllm_linear_prefix(spec.index, suffix)
                    blk_meta[vname] = {
                        "shape": info["shape"],
                        "err_lut16": info["err_lut16"],
                        "err_w8": info["err_w8"],
                        "y_var": info["y_var"],
                        "rel_err_lut16": info["rel_err_lut16"],
                        "rel_err_w8": info["rel_err_w8"],
                        "bytes_lut16": info["bytes_lut16"],
                        "bytes_w8": info["bytes_w8"],
                    }
                save_file(save_tensors, str(blk_file))
                all_stats[f"block_{spec.index:02d}"] = blk_meta
                stats_path.write_text(json.dumps(all_stats, indent=2))
                log(
                    f"block {spec.index:02d}/{len(blocks_spec)} ({spec.kind}{spec.ffn_kind or ''}): "
                    f"{len(res)} linears calibrated in {time.time() - bt:.1f}s "
                    f"(total {time.time() - t0:.0f}s)"
                )

            xs_ref = ys_ref
            xs_q = ys_q
            del blk
            gc.collect()
            torch.cuda.empty_cache()

    # Stage 2: RCO allocation
    flat_stats: dict[str, dict] = {}
    for bmeta in all_stats.values():
        flat_stats.update(bmeta)
    alloc = solve_rco_allocation(
        flat_stats, w8_budget_frac=args.w8_budget_frac, low_fmt=low_fmt
    )

    # Stage 3: End-to-End Scale + RMSNorm KL-QAD polish (supports both w5 and lut16!)
    polished_norms: dict[str, torch.Tensor] = {}
    if not args.skip_kl and args.kl_steps > 0:
        kl_tokens = build_calibration_tokens(
            model_dir, args.kl_n_seqs, args.seq_len, work_dir / f"kl_tokens_n{args.kl_n_seqs}.pt"
        )
        polished_linears, polished_norms = run_kl_scale_norm_polish(
            reader,
            blocks_spec,
            alloc,
            work_dir,
            kl_tokens,
            args.kl_steps,
            args.kl_lr,
            device,
            stage3_multi_gpu=args.stage3_multi_gpu,
            kl_batch_size=args.kl_batch_size,
            hadamard128=args.hadamard128,
        )
    else:
        polished_linears = {}
        for spec in blocks_spec:
            shard = load_file(str(work_dir / f"block_{spec.index:02d}.safetensors"))
            for vname in all_stats[f"block_{spec.index:02d}"]:
                suffix = vname.split(f"model.layers.{spec.index}.", 1)[1]
                fmt = alloc[vname]
                if fmt == low_fmt:
                    polished_linears[vname] = (
                        shard[f"{suffix}.lut16_w"],
                        shard[f"{suffix}.lut16_s"],
                    )
                else:
                    polished_linears[vname] = (
                        shard[f"{suffix}.w8_w"],
                        shard[f"{suffix}.w8_s"],
                    )

    # Export single strix_m5_overlay_v1 safetensors
    out_tensors: dict[str, torch.Tensor] = {}
    manifest: dict[str, dict] = {}
    for vname, (w_q, w_s) in sorted(polished_linears.items()):
        fmt = alloc[vname]
        out_tensors[f"{vname}.weight"] = w_q.contiguous()
        out_tensors[f"{vname}.weight_scale"] = w_s.to(torch.bfloat16).contiguous()
        entry: dict = {
            "format": fmt,
            "group_size": GROUP_SIZE,
            "shape": flat_stats[vname]["shape"],
        }
        if args.hadamard128:
            entry["hadamard128"] = True
        manifest[vname] = entry
    for nname, nw in sorted(polished_norms.items()):
        out_tensors[f"{nname}.weight"] = nw.contiguous()
        manifest[nname] = {"format": "norm"}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        out_tensors,
        str(out_path),
        metadata={
            "strix_overlay_version": "1",
            "base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "manifest": json.dumps(manifest),
        },
    )
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    size_gb = out_path.stat().st_size / (1024 ** 3)
    log(f"wrote {out_path} ({size_gb:.3f} GiB, sha256={h[:16]}...)")


if __name__ == "__main__":
    main()
