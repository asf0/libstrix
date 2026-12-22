# SPDX-License-Identifier: GPL-3.0-only
"""Clean-room GSQ-RCO + Scale+Norm KL-QAD for Muse-Glimmer-1.5-30B on Colab G4.

Supports two quantization modes over the 52 dense decoder layers (260 fused
vLLM linears: qkv_proj, output_gate_proj, o_proj, gate_up_proj, down_proj):
  - `--mode w5`:    5-bit uniform symmetric W5A16-G32 (31 levels, [-15..15]) + RCO W8A16
  - `--mode lut16`: 4-bit Gaussian Lloyd-Max LUT16-G32 + RCO W8A16

Writes a compact `strix_overlay_v1` safetensors overlay keyed by vLLM module
paths (`model.layers.{l}.*`, `model.norm`) so `libstrix` loads it over the
stock `meta-models/Muse-Glimmer-1.5-30B` checkpoint (keeping vision, embeddings,
and lm_head untouched and keeping DFlash2 assistant speculation compatible).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

# ---------------------------------------------------------------------------
# Codebook & bit-packing primitives (exact match with libstrix HIP kernels)
# ---------------------------------------------------------------------------

# Exact unit-normalized 8-level symmetric Lloyd-Max magnitudes matching
# `csrc/moe/w4_lut16.h`, `lut16_gemv.hip`, and `lut16_wmma_gemm.hip` (max=1.0).
LUT16_MAGS = torch.tensor(
    [
        0.04345703125,  # 0x3D32
        0.1328125,      # 0x3E08
        0.2314453125,   # 0x3E6D
        0.3359375,      # 0x3EAC
        0.453125,       # 0x3EE8
        0.58984375,     # 0x3F17
        0.7578125,      # 0x3F42
        1.0,            # 0x3F80
    ],
    dtype=torch.float32,
)
# Sign-magnitude 4-bit nibble -> value: bits [3]=sign (1=neg), [2:0]=mag_idx
LUT16_TABLE = torch.cat([LUT16_MAGS, -LUT16_MAGS], dim=0)  # [16]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[muse-gsq {ts}] {msg}", flush=True)


class ShardedSafetensorsIndex:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self._handles: dict[str, object] = {}

    def _open(self, fname: str):
        h = self._handles.get(fname)
        if h is None:
            if len(self._handles) >= 12:
                self._handles.clear()
            h = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def get_bf16(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        t = self._open(self.weight_map[key]).get_tensor(key).to(torch.bfloat16)
        return t.to(device) if str(device) != "cpu" else t

    def close(self) -> None:
        self._handles.clear()


def pack_u4_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] uint8 values in [0..15] into [N, K/2] uint8 (low nibble even, high nibble odd)."""
    u = nibbles.to(torch.uint8)
    return (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)


def unpack_u4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    N, K2 = packed.shape
    out = torch.empty((N, K2 * 2), dtype=torch.uint8, device=packed.device)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = (packed >> 4) & 0x0F
    return out


def pack_u5_bits(q_u5: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] uint8 values in [0..31] (K % 8 == 0) into [N, K*5/8] uint8.

    Matches `pack_w5g32` in `colab_mistral5_common.py` (split 4+1 wave32 layout):
      - bytes 0..3: low 4 bits of all 8 values (lo nibble even, hi nibble odd)
      - byte 4:     high 1 bit of all 8 values (bit j = bit 4 of elem j)
    """
    N, K = q_u5.shape
    assert K % 8 == 0
    u = q_u5.to(torch.uint8).view(N, K // 8, 8)
    lo = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)  # [N, K/8, 4]
    hi = torch.zeros((N, K // 8, 1), dtype=torch.uint8, device=u.device)
    for j in range(8):
        hi[..., 0] |= ((u[..., j] >> 4) & 1) << j
    return torch.cat([lo, hi], dim=-1).reshape(N, (K // 8) * 5).contiguous()


def unpack_u5_bits(packed: torch.Tensor) -> torch.Tensor:
    N, B = packed.shape
    assert B % 5 == 0
    G = B // 5
    blk = packed.view(N, G, 5)
    lo = blk[..., :4]
    hi = blk[..., 4]
    u = torch.empty((N, G, 8), dtype=torch.uint8, device=packed.device)
    u[..., 0::2] = lo & 0x0F
    u[..., 1::2] = (lo >> 4) & 0x0F
    for j in range(8):
        u[..., j] |= ((hi >> j) & 1) << 4
    return u.reshape(N, G * 8).contiguous()


def quantize_rtn_lut16_g32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RTN quantize [N, K] bf16 -> (packed_u4 [N, K/2] uint8, scales [N, K/32] bf16)."""
    N, K = w.shape
    dev = w.device
    mags = LUT16_MAGS.to(dev)
    wg = w.float().view(N, K // 32, 32)
    # Optimal initial scale matches unit-normalized LUT16 max = 1.0
    s = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8).to(torch.bfloat16)
    sf = s.float()
    normed = wg / sf
    sign = (normed < 0).to(torch.uint8)
    idx = (normed.abs().unsqueeze(-1) - mags).abs().argmin(dim=-1).to(torch.uint8)
    nib = (sign << 3) | idx
    return pack_u4_nibbles(nib.view(N, K)), s.squeeze(-1).contiguous()


def dequant_lut16_g32(w_packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    table = LUT16_TABLE.to(w_packed.device)
    nib = unpack_u4_nibbles(w_packed).long()
    N, K = nib.shape
    vals = table[nib].view(N, K // 32, 32) * scales.float().unsqueeze(-1)
    return vals.view(N, K).to(torch.bfloat16)


def quantize_rtn_w5_g32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RTN quantize [N, K] bf16 -> (packed_u5 [N, K*5/8] uint8, scales [N, K/32] bf16).

    Signed 5-bit in [-15, +15] stored biased +16 in [1..31] (center=16).
    """
    N, K = w.shape
    wg = w.float().view(N, K // 32, 32)
    s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 15.0).to(torch.bfloat16)
    q = torch.round(wg / s.float()).clamp(-15.0, 15.0).to(torch.int32) + 16
    return pack_u5_bits(q.view(N, K).to(torch.uint8)), s.squeeze(-1).contiguous()


def dequant_w5_g32(w_packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    q = unpack_u5_bits(w_packed).float() - 16.0
    N, K = q.shape
    vals = q.view(N, K // 32, 32) * scales.float().unsqueeze(-1)
    return vals.view(N, K).to(torch.bfloat16)


def quantize_rtn_w8_g32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    N, K = w.shape
    wg = w.float().view(N, K // 32, 32)
    s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
    q = (torch.round(wg / s.float()).clamp(-127.0, 127.0).to(torch.int32) + 128).to(torch.uint8)
    return q.view(N, K).contiguous(), s.squeeze(-1).contiguous()


def dequant_w8_g32(w_u8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    N, K = w_u8.shape
    vals = (w_u8.float().view(N, K // 32, 32) - 128.0) * scales.float().unsqueeze(-1)
    return vals.view(N, K).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Muse-Glimmer-1.5-30B exact pure-PyTorch forward primitives
# ---------------------------------------------------------------------------


def rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm_weighted(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())).to(
        x.dtype
    )


def apply_neox_rope(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-dim NeoX RoPE on q,k: [B, T, H, D], positions: [T]."""
    D = q.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=q.device, dtype=torch.float32) / D))
    freqs = torch.einsum("t,d->td", positions.float(), inv_freq)[None, :, None, :]
    cos, sin = freqs.cos(), freqs.sin()

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)

    return _rot(q), _rot(k)


def load_fused_layer_weights(
    idx: ShardedSafetensorsIndex, layer_idx: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """Load a Muse-Glimmer layer into fused vLLM linear shapes."""
    p = f"model.language_model.layers.{layer_idx}"
    wq = idx.get_bf16(f"{p}.self_attn.q_proj.weight", device)
    wk = idx.get_bf16(f"{p}.self_attn.k_proj.weight", device)
    wv = idx.get_bf16(f"{p}.self_attn.v_proj.weight", device)
    w_qkv = torch.cat([wq, wk, wv], dim=0).contiguous()
    del wq, wk, wv

    w_gate = idx.get_bf16(f"{p}.mlp.gate_proj.weight", device)
    w_up = idx.get_bf16(f"{p}.mlp.up_proj.weight", device)
    w_gu = torch.cat([w_gate, w_up], dim=0).contiguous()
    del w_gate, w_up

    return {
        "self_attn.qkv_proj": w_qkv,
        "self_attn.output_gate_proj": idx.get_bf16(f"{p}.self_attn.gate_proj.weight", device),
        "self_attn.o_proj": idx.get_bf16(f"{p}.self_attn.o_proj.weight", device),
        "mlp.gate_up_proj": w_gu,
        "mlp.down_proj": idx.get_bf16(f"{p}.mlp.down_proj.weight", device),
        "input_layernorm": idx.get_bf16(f"{p}.input_layernorm.weight", device),
        "post_attention_layernorm": idx.get_bf16(f"{p}.post_attention_layernorm.weight", device),
        "pre_feedforward_layernorm": idx.get_bf16(f"{p}.pre_feedforward_layernorm.weight", device),
        "post_feedforward_layernorm": idx.get_bf16(f"{p}.post_feedforward_layernorm.weight", device),
    }


def muse_layer_forward(
    h: torch.Tensor,
    positions: torch.Tensor,
    cfg: dict,
    layer_idx: int,
    fn_qkv,
    fn_out_gate,
    fn_o,
    fn_gu,
    fn_down,
    in_norm: torch.Tensor,
    post_attn_norm: torch.Tensor,
    pre_ffn_norm: torch.Tensor,
    post_ffn_norm: torch.Tensor,
) -> torch.Tensor:
    B, T, _ = h.shape
    eps = float(cfg["rms_norm_eps"])
    post_eps = float(cfg["post_norm_eps"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    q_sz = n_heads * hd
    kv_sz = n_kv * hd
    qk_scale = float(cfg["qk_scale_factor"])
    theta = float(cfg["layer_rope_theta"][layer_idx])

    res = h
    x = gemma_rms_norm(h, in_norm, eps)
    qkv = fn_qkv(x)
    q, k, v = qkv.split([q_sz, kv_sz, kv_sz], dim=-1)
    q = (rms_norm_weightless(q.view(B, T, n_heads, hd), eps).float() * qk_scale).to(v.dtype)
    k = rms_norm_weightless(k.view(B, T, n_kv, hd), eps).to(v.dtype)
    v = v.view(B, T, n_kv, hd)
    if theta > 0.0:
        q, k = apply_neox_rope(q, k, positions, theta)
    # T <= 1024 <= sliding_window (2048), so causal SDPA is exact for both sliding and full!
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        enable_gqa=True,
    ).transpose(1, 2).reshape(B, T, q_sz)
    gate = fn_out_gate(x)
    attn = torch.sigmoid(gate.float()).to(attn.dtype) * attn
    attn_out = fn_o(attn)
    h = res + gemma_rms_norm(attn_out, post_attn_norm, post_eps)

    res = h
    x = gemma_rms_norm(h, pre_ffn_norm, eps)
    gu = fn_gu(x)
    g_part, u_part = gu.chunk(2, dim=-1)
    mlp_out = fn_down(F.silu(g_part) * u_part)
    h = res + gemma_rms_norm(mlp_out, post_ffn_norm, post_eps)
    return h


# ---------------------------------------------------------------------------
# Differentiable GSQ modules (multiplicative s_init * (1 + s_delta))
# ---------------------------------------------------------------------------


class GSQLinear(nn.Module):
    """Block-wise GSQ linear for `lut16` or `w5` with STE + multiplicative scale param."""

    def __init__(self, w_bf16: torch.Tensor, mode: str) -> None:
        super().__init__()
        self.mode = mode
        N, K = w_bf16.shape
        self.N, self.K = N, K
        self.register_buffer("w_orig", w_bf16.detach().clone())

        if mode == "lut16":
            w_q, s_init = quantize_rtn_lut16_g32(w_bf16)
            w_dq = dequant_lut16_g32(w_q, s_init)
            self.register_buffer("mags", LUT16_MAGS.to(w_bf16.device))
            self.register_buffer("table", LUT16_TABLE.to(w_bf16.device))
            # Soft latent in normalized codebook units (initialized from w_orig / s_init)
            z_init = (w_bf16.float().view(N, K // 32, 32) / s_init.float().clamp_min(1e-8).unsqueeze(-1)).view(
                N, K
            )
            self.z = nn.Parameter(z_init)
        elif mode == "w5":
            w_q, s_init = quantize_rtn_w5_g32(w_bf16)
            w_dq = dequant_w5_g32(w_q, s_init)
            z_init = (w_bf16.float().view(N, K // 32, 32) / s_init.float().clamp_min(1e-8).unsqueeze(-1)).view(
                N, K
            )
            self.z = nn.Parameter(z_init)
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

        self.register_buffer("s_init", s_init.float())  # [N, K/32]
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))
        self.register_buffer("rtn_q", w_q)
        self.register_buffer("rtn_s", s_init)
        del w_dq

    def _quant_ste(self) -> torch.Tensor:
        s = (self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).float()
        s_ste = (self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)) + (
            s - self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)
        ).detach()
        zg = self.z.view(self.N, self.K // 32, 32)
        if self.mode == "lut16":
            sign = (zg < 0).to(torch.long)
            idx = (zg.abs().unsqueeze(-1) - self.mags).abs().argmin(dim=-1)
            q_val = self.table[(sign << 3) | idx]
        else:
            q_val = torch.round(zg).clamp(-15.0, 15.0)
        q_ste = zg + (q_val - zg).detach()
        return (q_ste * s_ste.unsqueeze(-1)).view(self.N, self.K).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._quant_ste())

    @torch.no_grad()
    def export_quant(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = (self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()
        zg = self.z.view(self.N, self.K // 32, 32)
        if self.mode == "lut16":
            sign = (zg < 0).to(torch.uint8)
            idx = (zg.abs().unsqueeze(-1) - self.mags).abs().argmin(dim=-1).to(torch.uint8)
            nib = ((sign << 3) | idx).view(self.N, self.K)
            return pack_u4_nibbles(nib), s
        q = (torch.round(zg).clamp(-15.0, 15.0).to(torch.int32) + 16).to(torch.uint8).view(self.N, self.K)
        return pack_u5_bits(q), s


# ---------------------------------------------------------------------------
# Corpus builder (balanced prose + code + math + FR/ES)
# ---------------------------------------------------------------------------


def build_corpus(tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    def _pack(texts: Iterator[str], target: int, tag: str) -> list[list[int]]:
        seqs: list[list[int]] = []
        buf: list[int] = []
        eos = tokenizer.eos_token_id or 200001
        for txt in texts:
            if not txt or len(txt) < 40:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= seq_len + 1:
                seqs.append(buf[: seq_len + 1])
                buf = buf[seq_len + 1 :]
                if len(seqs) >= target:
                    _log(f"corpus[{tag}]: {len(seqs)}/{target} seqs of {seq_len} tok")
                    return seqs
        _log(f"corpus[{tag}]: {len(seqs)}/{target} seqs of {seq_len} tok")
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
        _pack((f"### Instruction:\n{r.get('instruction','')}\n### Code:\n{r.get('output','')}" for r in ds_c), n_code, "code-python")
    )

    ds_m = load_dataset("openai/gsm8k", "main", split="train")
    all_seqs.extend(_pack((f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_m), n_math, "gsm8k"))

    for lang, n_l in [("20231101.fr", n_fr), ("20231101.es", n_es)]:
        ds_l = load_dataset("wikimedia/wikipedia", lang, split="train", streaming=True)
        all_seqs.extend(_pack((r["text"] for r in ds_l), n_l, f"wiki-{lang[-2:]}"))

    perm = torch.randperm(len(all_seqs), generator=torch.Generator().manual_seed(123)).tolist()
    return torch.tensor([all_seqs[i] for i in perm[:n_seqs]], dtype=torch.int32)


# ---------------------------------------------------------------------------
# Stage 1: Block-wise GSQ + per-linear sensitivity measurement for RCO
# ---------------------------------------------------------------------------

LINEAR_KEYS = [
    "self_attn.qkv_proj",
    "self_attn.output_gate_proj",
    "self_attn.o_proj",
    "mlp.gate_up_proj",
    "mlp.down_proj",
]


def run_stage1_gsq(
    model_dir: Path,
    work_dir: Path,
    cfg: dict,
    mode: str,
    n_calib: int,
    seq_len: int,
    batch_size: int,
    gsq_steps: int,
    gsq_lr: float,
) -> list[dict]:
    from transformers import AutoTokenizer

    n_layers = int(cfg["num_hidden_layers"])
    dev = torch.device("cuda")
    idx = ShardedSafetensorsIndex(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    seqs = build_corpus(tokenizer, n_calib, seq_len)  # [N, T+1]
    inp_ids = seqs[:, :seq_len]
    N, T = inp_ids.shape
    positions = torch.arange(T, device=dev, dtype=torch.long)

    # Initial embedding -> weightless RMSNorm -> CPU buffer [N, T, H]
    embed_w = idx.get_bf16("model.language_model.embed_tokens.weight", dev)
    eps = float(cfg["rms_norm_eps"])
    hidden_cpu = torch.empty((N, T, int(cfg["hidden_size"])), dtype=torch.bfloat16)
    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        e = F.embedding(inp_ids[b0:b1].to(dev), embed_w)
        hidden_cpu[b0:b1] = rms_norm_weightless(e, eps).cpu()
    del embed_w
    torch.cuda.empty_cache()

    # Quick BF16 teacher sanity check on seq 0 BEFORE calibrating (uses only 1 seq, ~5s!)
    sanity_flag = work_dir / "sanity_ok.txt"
    if not sanity_flag.exists():
        _log("running 1-seq BF16 teacher PPL sanity check across all 52 layers...")
        h0 = hidden_cpu[:1].to(dev)
        with torch.no_grad():
            for l in range(n_layers):
                lw = load_fused_layer_weights(idx, l, dev)
                h0 = muse_layer_forward(
                    h0,
                    positions,
                    cfg,
                    l,
                    lambda x, w=lw["self_attn.qkv_proj"]: F.linear(x, w),
                    lambda x, w=lw["self_attn.output_gate_proj"]: F.linear(x, w),
                    lambda x, w=lw["self_attn.o_proj"]: F.linear(x, w),
                    lambda x, w=lw["mlp.gate_up_proj"]: F.linear(x, w),
                    lambda x, w=lw["mlp.down_proj"]: F.linear(x, w),
                    lw["input_layernorm"],
                    lw["post_attention_layernorm"],
                    lw["pre_feedforward_layernorm"],
                    lw["post_feedforward_layernorm"],
                )
                del lw
            final_norm = idx.get_bf16("model.language_model.norm.weight", dev)
            lm_head_w = idx.get_bf16("lm_head.weight", dev)
            h0 = rms_norm_weighted(h0, final_norm, eps)
            logits = F.linear(h0, lm_head_w).float() * float(cfg["output_multiplier"])
            cap = float(cfg["final_logit_softcapping"])
            logits = cap * torch.tanh(logits / cap)
            tgt = seqs[0, 1 : T + 1].to(dev, dtype=torch.long)
            ce = F.cross_entropy(logits[0], tgt).item()
            ppl = math.exp(ce)
            _log(f"BF16 teacher sanity check: seq0 CE={ce:.4f}, PPL={ppl:.2f}")
            if ce > 4.0:
                raise RuntimeError(f"Sanity check FAILED: seq0 CE={ce:.4f}, PPL={ppl:.2f}")
            del h0, final_norm, lm_head_w, logits
        torch.cuda.empty_cache()
        sanity_flag.write_text(f"CE={ce:.4f} PPL={ppl:.2f}\n")

    sens_records: list[dict] = []
    t_all = time.time()

    for l in range(n_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        meta_file = work_dir / f"block_{l:02d}.json"
        lw = load_fused_layer_weights(idx, l, dev)

        # Compute exact BF16 target outputs for this block (used both for GSQ and to advance h)
        target_out_cpu = torch.empty_like(hidden_cpu)
        with torch.no_grad():
            for b0 in range(0, N, batch_size):
                b1 = min(N, b0 + batch_size)
                hb = hidden_cpu[b0:b1].to(dev)
                ob = muse_layer_forward(
                    hb,
                    positions,
                    cfg,
                    l,
                    lambda x, w=lw["self_attn.qkv_proj"]: F.linear(x, w),
                    lambda x, w=lw["self_attn.output_gate_proj"]: F.linear(x, w),
                    lambda x, w=lw["self_attn.o_proj"]: F.linear(x, w),
                    lambda x, w=lw["mlp.gate_up_proj"]: F.linear(x, w),
                    lambda x, w=lw["mlp.down_proj"]: F.linear(x, w),
                    lw["input_layernorm"],
                    lw["post_attention_layernorm"],
                    lw["pre_feedforward_layernorm"],
                    lw["post_feedforward_layernorm"],
                )
                target_out_cpu[b0:b1] = ob.cpu()

        if blk_file.exists() and meta_file.exists():
            rec = json.loads(meta_file.read_text())
            sens_records.extend(rec["sens"])
            hidden_cpu = target_out_cpu
            del lw
            torch.cuda.empty_cache()
            continue

        t0 = time.time()
        mods = {k: GSQLinear(lw[k], mode=mode) for k in LINEAR_KEYS}

        # Measure RTN block MSE
        def _eval_block_mse(use_rtn: bool = False) -> float:
            tot = 0.0
            cnt = 0
            with torch.no_grad():
                for b0 in range(0, N, batch_size):
                    b1 = min(N, b0 + batch_size)
                    hb = hidden_cpu[b0:b1].to(dev)
                    tb = target_out_cpu[b0:b1].to(dev)
                    if use_rtn:
                        dq_fn = dequant_lut16_g32 if mode == "lut16" else dequant_w5_g32
                        w_map = {k: dq_fn(mods[k].rtn_q, mods[k].rtn_s) for k in LINEAR_KEYS}
                        fns = {k: (lambda x, w=w_map[k]: F.linear(x, w)) for k in LINEAR_KEYS}
                    else:
                        fns = {k: mods[k] for k in LINEAR_KEYS}
                    ob = muse_layer_forward(
                        hb,
                        positions,
                        cfg,
                        l,
                        fns["self_attn.qkv_proj"],
                        fns["self_attn.output_gate_proj"],
                        fns["self_attn.o_proj"],
                        fns["mlp.gate_up_proj"],
                        fns["mlp.down_proj"],
                        lw["input_layernorm"],
                        lw["post_attention_layernorm"],
                        lw["pre_feedforward_layernorm"],
                        lw["post_feedforward_layernorm"],
                    )
                    tot += F.mse_loss(ob.float(), tb.float(), reduction="sum").item()
                    cnt += ob.numel()
            return tot / max(1, cnt)

        rtn_mse = _eval_block_mse(use_rtn=True)

        # Optimize all 5 linears jointly against BF16 block output
        opt = torch.optim.Adam(
            [
                {"params": [m.z for m in mods.values()], "lr": gsq_lr},
                {"params": [m.s_delta for m in mods.values()], "lr": gsq_lr * 0.02},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=gsq_steps, eta_min=gsq_lr * 0.05)

        for step in range(gsq_steps):
            bidx = torch.randint(0, N, (batch_size,))
            hb = hidden_cpu[bidx].to(dev)
            tb = target_out_cpu[bidx].to(dev)
            opt.zero_grad(set_to_none=True)
            ob = muse_layer_forward(
                hb,
                positions,
                cfg,
                l,
                mods["self_attn.qkv_proj"],
                mods["self_attn.output_gate_proj"],
                mods["self_attn.o_proj"],
                mods["mlp.gate_up_proj"],
                mods["mlp.down_proj"],
                lw["input_layernorm"],
                lw["post_attention_layernorm"],
                lw["pre_feedforward_layernorm"],
                lw["post_feedforward_layernorm"],
            )
            loss = F.mse_loss(ob.float(), tb.float())
            loss.backward()
            opt.step()
            sched.step()

        gsq_mse = _eval_block_mse(use_rtn=False)
        use_gsq = gsq_mse <= rtn_mse
        tag = "GSQ" if use_gsq else "RTN-FALLBACK"

        # Export low-bit AND W8 candidates + measure per-linear sensitivity (low-bit vs W8 error)
        save_tensors: dict[str, torch.Tensor] = {}
        blk_sens: list[dict] = []
        dq_low = dequant_lut16_g32 if mode == "lut16" else dequant_w5_g32

        with torch.no_grad():
            # Cache W8 + low-bit dequants to measure isolated per-linear sensitivity
            low_pairs = {}
            w8_pairs = {}
            for k in LINEAR_KEYS:
                if use_gsq:
                    lq, ls = mods[k].export_quant()
                else:
                    lq, ls = mods[k].rtn_q, mods[k].rtn_s
                w8q, w8s = quantize_rtn_w8_g32(lw[k])
                low_pairs[k] = (lq, ls)
                w8_pairs[k] = (w8q, w8s)
                save_tensors[f"{k}.low_q"] = lq.cpu()
                save_tensors[f"{k}.low_s"] = ls.cpu()
                save_tensors[f"{k}.w8_q"] = w8q.cpu()
                save_tensors[f"{k}.w8_s"] = w8s.cpu()

            # Measure each linear's isolated block MSE gain when upgraded from low-bit -> W8
            # (evaluated on 8 sequences for speed)
            hb_s = hidden_cpu[: min(8, N)].to(dev)
            tb_s = target_out_cpu[: min(8, N)].to(dev)
            for k in LINEAR_KEYS:
                w_low = dq_low(*low_pairs[k])
                w_w8 = dequant_w8_g32(*w8_pairs[k])

                def _run_one(k_sub: str, w_sub: torch.Tensor) -> float:
                    fns = {
                        kk: (lambda x, w=(w_sub if kk == k_sub else lw[kk]): F.linear(x, w))
                        for kk in LINEAR_KEYS
                    }
                    ob = muse_layer_forward(
                        hb_s,
                        positions,
                        cfg,
                        l,
                        fns["self_attn.qkv_proj"],
                        fns["self_attn.output_gate_proj"],
                        fns["self_attn.o_proj"],
                        fns["mlp.gate_up_proj"],
                        fns["mlp.down_proj"],
                        lw["input_layernorm"],
                        lw["post_attention_layernorm"],
                        lw["pre_feedforward_layernorm"],
                        lw["post_feedforward_layernorm"],
                    )
                    return F.mse_loss(ob.float(), tb_s.float()).item()

                err_low = _run_one(k, w_low)
                err_w8 = _run_one(k, w_w8)
                n_out, k_in = int(lw[k].shape[0]), int(lw[k].shape[1])
                low_bytes = int(low_pairs[k][0].numel() + low_pairs[k][1].numel() * 2)
                w8_bytes = int(w8_pairs[k][0].numel() + w8_pairs[k][1].numel() * 2)
                blk_sens.append(
                    {
                        "layer": l,
                        "key": k,
                        "vllm_prefix": f"model.layers.{l}.{k}",
                        "shape": [n_out, k_in],
                        "err_low": err_low,
                        "err_w8": err_w8,
                        "gain": max(0.0, err_low - err_w8),
                        "extra_bytes": w8_bytes - low_bytes,
                        "low_bytes": low_bytes,
                        "w8_bytes": w8_bytes,
                    }
                )

        save_file(save_tensors, str(blk_file))
        meta_file.write_text(json.dumps({"rtn_mse": rtn_mse, "gsq_mse": gsq_mse, "tag": tag, "sens": blk_sens}))
        sens_records.extend(blk_sens)

        dt = time.time() - t0
        _log(
            f"layer {l:02d}/{n_layers} MSE: rtn={rtn_mse:.6f} -> gsq={gsq_mse:.6f} ({tag}) "
            f"[{dt:.1f}s, total {time.time() - t_all:.0f}s]"
        )

        # Advance hidden_cpu with exact BF16 outputs (keeps calibration inputs clean across layers)
        hidden_cpu = target_out_cpu
        del mods, lw, save_tensors, low_pairs, w8_pairs, opt, sched
        torch.cuda.empty_cache()

    idx.close()
    return sens_records


# ---------------------------------------------------------------------------
# Stage 2: Exact RCO allocation + Export (and optional Scale+Norm KL-QAD)
# ---------------------------------------------------------------------------


def select_rco_allocation(sens_records: list[dict], w8_budget_frac: float) -> set[str]:
    """Greedy gain-per-byte knapsack selecting top `w8_budget_frac` of total extra bytes for W8."""
    total_extra = sum(r["extra_bytes"] for r in sens_records)
    budget = int(total_extra * w8_budget_frac)
    ranked = sorted(sens_records, key=lambda r: r["gain"] / max(1, r["extra_bytes"]), reverse=True)
    chosen: set[str] = set()
    used = 0
    for r in ranked:
        if used + r["extra_bytes"] <= budget and r["gain"] > 0:
            chosen.add(r["vllm_prefix"])
            used += r["extra_bytes"]
    return chosen


class FrozenScaleLinear(nn.Module):
    """Frozen quantized codes (`lut16g32`, `w5g32`, `w8g32`) with trainable multiplicative scales."""

    def __init__(self, fmt: str, w_q: torch.Tensor, s_bf16: torch.Tensor) -> None:
        super().__init__()
        self.fmt = fmt
        self.register_buffer("w_q", w_q)
        self.register_buffer("s_init", s_bf16.to(torch.bfloat16))
        self.s_delta = nn.Parameter(torch.zeros(s_bf16.shape, dtype=torch.float32, device=w_q.device))
        if fmt == "lut16g32":
            self.register_buffer("table", LUT16_TABLE.to(device=w_q.device, dtype=torch.bfloat16))

    def _dequant(self) -> torch.Tensor:
        s_eff = self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_bf16 = s_eff.to(torch.bfloat16)
        s_ste = (s_eff + (s_bf16.float() - s_eff).detach()).to(torch.bfloat16)
        if self.fmt == "lut16g32":
            nib = unpack_u4_nibbles(self.w_q).long()
            N, K = nib.shape
            return (self.table[nib].view(N, K // 32, 32) * s_ste.unsqueeze(-1)).view(N, K)
        if self.fmt == "w5g32":
            q = unpack_u5_bits(self.w_q).to(torch.bfloat16).sub_(16.0)
            N, K = q.shape
            return (q.view(N, K // 32, 32) * s_ste.unsqueeze(-1)).view(N, K)
        N, K = self.w_q.shape
        return (self.w_q.to(torch.bfloat16).sub_(128.0).view(N, K // 32, 32) * s_ste.unsqueeze(-1)).view(
            N, K
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._dequant())

    @torch.no_grad()
    def current_scale_bf16(self) -> torch.Tensor:
        return (self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()


class QuantizedMuseLayer(nn.Module):
    def __init__(self, layer_idx: int, cfg: dict, linears: dict[str, FrozenScaleLinear], norms: dict[str, torch.Tensor]):
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.qkv_proj = linears["self_attn.qkv_proj"]
        self.output_gate_proj = linears["self_attn.output_gate_proj"]
        self.o_proj = linears["self_attn.o_proj"]
        self.gate_up_proj = linears["mlp.gate_up_proj"]
        self.down_proj = linears["mlp.down_proj"]
        self.in_norm = nn.Parameter(norms["input_layernorm"].float())
        self.post_attn_norm = nn.Parameter(norms["post_attention_layernorm"].float())
        self.pre_ffn_norm = nn.Parameter(norms["pre_feedforward_layernorm"].float())
        self.post_ffn_norm = nn.Parameter(norms["post_feedforward_layernorm"].float())

    def forward(self, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return muse_layer_forward(
            h,
            positions,
            self.cfg,
            self.layer_idx,
            self.qkv_proj,
            self.output_gate_proj,
            self.o_proj,
            self.gate_up_proj,
            self.down_proj,
            self.in_norm.to(torch.bfloat16),
            self.post_attn_norm.to(torch.bfloat16),
            self.pre_ffn_norm.to(torch.bfloat16),
            self.post_ffn_norm.to(torch.bfloat16),
        )


def run_kl_qad_and_export(
    model_dir: Path,
    work_dir: Path,
    out_path: Path,
    cfg: dict,
    mode: str,
    w8_chosen: set[str],
    skip_kl: bool,
    kl_n_seqs: int,
    kl_steps: int,
    kl_lr: float,
    seq_len: int,
    teacher_cache: Path | None = None,
) -> None:
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoTokenizer

    n_layers = int(cfg["num_hidden_layers"])
    low_fmt = "lut16g32" if mode == "lut16" else "w5g32"
    idx = ShardedSafetensorsIndex(model_dir)
    dev = torch.device("cuda")
    eps = float(cfg["rms_norm_eps"])
    out_mult = float(cfg["output_multiplier"])
    softcap = float(cfg["final_logit_softcapping"])

    def _export(student_layers: nn.ModuleList | None, final_norm_p: nn.Parameter | None) -> None:
        out_tensors: dict[str, torch.Tensor] = {}
        manifest: dict[str, dict] = {}
        n_low = 0
        n_w8 = 0
        for l in range(n_layers):
            bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
            lp = f"model.language_model.layers.{l}"
            for k in LINEAR_KEYS:
                vp = f"model.layers.{l}.{k}"
                if vp in w8_chosen:
                    fmt = "w8g32"
                    w_q = bt[f"{k}.w8_q"]
                    w_s = (
                        getattr(student_layers[l], k.split(".")[-1]).current_scale_bf16().cpu()
                        if student_layers is not None
                        else bt[f"{k}.w8_s"]
                    )
                    n_w8 += 1
                else:
                    fmt = low_fmt
                    w_q = bt[f"{k}.low_q"]
                    w_s = (
                        getattr(student_layers[l], k.split(".")[-1]).current_scale_bf16().cpu()
                        if student_layers is not None
                        else bt[f"{k}.low_s"]
                    )
                    n_low += 1
                out_tensors[f"{vp}.weight"] = w_q.contiguous()
                out_tensors[f"{vp}.weight_scale"] = w_s.to(torch.bfloat16).contiguous()
                k_in = int(w_s.shape[1]) * 32
                manifest[vp] = {"format": fmt, "group_size": 32, "shape": [int(w_q.shape[0]), k_in]}

            for nk, attr in [
                ("input_layernorm", "in_norm"),
                ("post_attention_layernorm", "post_attn_norm"),
                ("pre_feedforward_layernorm", "pre_ffn_norm"),
                ("post_feedforward_layernorm", "post_ffn_norm"),
            ]:
                vp = f"model.layers.{l}.{nk}"
                nw = (
                    getattr(student_layers[l], attr).detach().to(torch.bfloat16).cpu()
                    if student_layers is not None
                    else idx.get_bf16(f"{lp}.{nk}.weight", "cpu")
                )
                out_tensors[f"{vp}.weight"] = nw.contiguous()
                manifest[vp] = {"format": "norm"}

        fn_w = (
            final_norm_p.detach().to(torch.bfloat16).cpu()
            if final_norm_p is not None
            else idx.get_bf16("model.language_model.norm.weight", "cpu")
        )
        out_tensors["model.norm.weight"] = fn_w.contiguous()
        manifest["model.norm"] = {"format": "norm"}

        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            out_tensors,
            str(out_path),
            metadata={
                "strix_overlay_version": "1",
                "model_family": "muse_glimmer",
                "base_model": str(model_dir.name),
                "mode": mode,
                "manifest": json.dumps(manifest),
            },
        )
        gb = out_path.stat().st_size / (1024**3)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
        _log(
            f"wrote {out_path} ({gb:.3f} GiB, {n_low} {low_fmt} + {n_w8} w8g32 + {n_layers*4+1} norms, "
            f"sha256={sha}...)"
        )

    if skip_kl:
        _export(None, None)
        idx.close()
        return

    # Cache BF16 teacher top-64 logits for kl_n_seqs (plus 16 held-out val seqs)
    teacher_pt = teacher_cache if teacher_cache is not None else (work_dir / f"teacher_top64_{kl_n_seqs}.pt")
    teacher_pt.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    n_val = 16
    n_total = kl_n_seqs + n_val

    if teacher_pt.exists():
        _log(f"reusing cached teacher logits {teacher_pt}")
        tdata = torch.load(teacher_pt, map_location="cpu", weights_only=True)
        seqs = tdata["seqs"]
        top_ids = tdata["top_ids"]
        top_lp = tdata["top_lp"]
    else:
        _log(f"caching BF16 teacher top-64 logits for {n_total} seqs of {seq_len} tok...")
        seqs = build_corpus(tokenizer, n_total, seq_len)
        inp_ids = seqs[:, :seq_len]
        positions = torch.arange(seq_len, device=dev, dtype=torch.long)

        embed_w = idx.get_bf16("model.language_model.embed_tokens.weight", dev)
        h_cpu = torch.empty((n_total, seq_len, int(cfg["hidden_size"])), dtype=torch.bfloat16)
        with torch.no_grad():
            for b0 in range(0, n_total, 8):
                b1 = min(n_total, b0 + 8)
                h_cpu[b0:b1] = rms_norm_weightless(F.embedding(inp_ids[b0:b1].to(dev), embed_w), eps).cpu()
        del embed_w

        t0 = time.time()
        with torch.no_grad():
            for l in range(n_layers):
                lw = load_fused_layer_weights(idx, l, dev)
                for b0 in range(0, n_total, 8):
                    b1 = min(n_total, b0 + 8)
                    hb = h_cpu[b0:b1].to(dev)
                    h_cpu[b0:b1] = muse_layer_forward(
                        hb,
                        positions,
                        cfg,
                        l,
                        lambda x, w=lw["self_attn.qkv_proj"]: F.linear(x, w),
                        lambda x, w=lw["self_attn.output_gate_proj"]: F.linear(x, w),
                        lambda x, w=lw["self_attn.o_proj"]: F.linear(x, w),
                        lambda x, w=lw["mlp.gate_up_proj"]: F.linear(x, w),
                        lambda x, w=lw["mlp.down_proj"]: F.linear(x, w),
                        lw["input_layernorm"],
                        lw["post_attention_layernorm"],
                        lw["pre_feedforward_layernorm"],
                        lw["post_feedforward_layernorm"],
                    ).cpu()
                del lw
                if (l + 1) % 13 == 0:
                    _log(f"  teacher layer {l+1}/{n_layers} ({time.time() - t0:.0f}s)")

            final_norm = idx.get_bf16("model.language_model.norm.weight", dev)
            lm_head_w = idx.get_bf16("lm_head.weight", dev)
            top_ids = torch.empty((n_total, seq_len, 64), dtype=torch.int32)
            top_lp = torch.empty((n_total, seq_len, 64), dtype=torch.float16)
            for b0 in range(0, n_total, 2):
                b1 = min(n_total, b0 + 2)
                hb = rms_norm_weighted(h_cpu[b0:b1].to(dev), final_norm, eps)
                logits = F.linear(hb, lm_head_w).float() * out_mult
                logits = softcap * torch.tanh(logits / softcap)
                lp = F.log_softmax(logits, dim=-1)
                vals, inds = torch.topk(lp, 64, dim=-1)
                top_ids[b0:b1] = inds.to(torch.int32).cpu()
                top_lp[b0:b1] = vals.to(torch.float16).cpu()
            del h_cpu, final_norm, lm_head_w
        torch.cuda.empty_cache()
        torch.save({"seqs": seqs, "top_ids": top_ids, "top_lp": top_lp}, teacher_pt)
        _log(f"cached teacher logits in {time.time() - t0:.0f}s")

    # Load full 52-layer quantized student on GPU (~18 GiB VRAM!)
    _log(f"loading 52-layer quantized student ({low_fmt}+w8g32) on GPU for Scale+Norm KL-QAD...")
    layers = nn.ModuleList()
    for l in range(n_layers):
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        lp = f"model.language_model.layers.{l}"
        lins = {}
        for k in LINEAR_KEYS:
            vp = f"model.layers.{l}.{k}"
            if vp in w8_chosen:
                lins[k] = FrozenScaleLinear("w8g32", bt[f"{k}.w8_q"].to(dev), bt[f"{k}.w8_s"].to(dev))
            else:
                lins[k] = FrozenScaleLinear(low_fmt, bt[f"{k}.low_q"].to(dev), bt[f"{k}.low_s"].to(dev))
        norms = {
            nk: idx.get_bf16(f"{lp}.{nk}.weight", dev)
            for nk in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            )
        }
        layers.append(QuantizedMuseLayer(l, cfg, lins, norms))

    embed_w_cpu = idx.get_bf16("model.language_model.embed_tokens.weight", "cpu")
    lm_head_w = idx.get_bf16("lm_head.weight", dev)
    final_norm_p = nn.Parameter(idx.get_bf16("model.language_model.norm.weight", dev).float())
    positions = torch.arange(seq_len, device=dev, dtype=torch.long)

    trainable = list(layers.parameters()) + [final_norm_p]
    _log(
        f"student loaded: {torch.cuda.memory_allocated() / 1024**3:.1f} GiB VRAM, "
        f"{sum(p.numel() for p in trainable) / 1e6:.2f}M trainable scale+norm params"
    )

    def _student_kl(seq_batch_cpu: torch.Tensor, ids_batch: torch.Tensor, lp_batch: torch.Tensor, grad: bool):
        emb = F.embedding(seq_batch_cpu[:, :seq_len].long(), embed_w_cpu).to(dev, non_blocking=True)
        h = rms_norm_weightless(emb, eps)
        for layer in layers:
            if grad:
                h = checkpoint(layer, h, positions, use_reentrant=False)
            else:
                h = layer(h, positions)
        h = rms_norm_weighted(h, final_norm_p.to(torch.bfloat16), eps)
        # Chunk lm_head along sequence (512 tok) so logits peak stays <0.5 GiB on 40 GB GPUs.
        kl_sum = None
        top1_sum = 0.0
        n_chunks = 0
        chunk_sz = 512
        for t0 in range(0, seq_len, chunk_sz):
            t1 = min(seq_len, t0 + chunk_sz)
            logits = F.linear(h[:, t0:t1], lm_head_w).float() * out_mult
            logits = softcap * torch.tanh(logits / softcap)
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            ids_c = ids_batch[:, t0:t1].long()
            q_log = logits.gather(-1, ids_c) - lse
            p_log = lp_batch[:, t0:t1].float()
            p = torch.softmax(p_log, dim=-1)
            kl_c = (p * (p_log - q_log)).sum(dim=-1).mean()
            kl_sum = kl_c if kl_sum is None else (kl_sum + kl_c)
            top1_sum += (logits.argmax(dim=-1) == ids_c[..., 0]).float().mean().item()
            n_chunks += 1
        return kl_sum / n_chunks, top1_sum / n_chunks

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        kls, t1s = [], []
        for i in range(kl_n_seqs, n_total):
            kl, t1 = _student_kl(seqs[i : i + 1], top_ids[i : i + 1].to(dev), top_lp[i : i + 1].to(dev), grad=False)
            kls.append(kl.item())
            t1s.append(t1)
        return sum(kls) / len(kls), sum(t1s) / len(t1s)

    best_kl, pre_t1 = _eval_val()
    _log(f"pre-KL-QAD val: top64_kl={best_kl:.5f}, top1={pre_t1*100:.2f}%")
    best_snap = {i: p.detach().cpu().clone() for i, p in enumerate(trainable)}

    opt = torch.optim.AdamW(trainable, lr=kl_lr, weight_decay=0.0, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=kl_steps, eta_min=kl_lr * 0.1)
    grad_accum = 8

    for step in range(1, kl_steps + 1):
        opt.zero_grad(set_to_none=True)
        tr_kl = 0.0
        for _ in range(grad_accum):
            si = int(torch.randint(0, kl_n_seqs, (1,)).item())
            kl, _ = _student_kl(
                seqs[si : si + 1],
                top_ids[si : si + 1].to(dev),
                top_lp[si : si + 1].to(dev),
                grad=True,
            )
            (kl / grad_accum).backward()
            tr_kl += kl.item() / grad_accum
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, foreach=False)
        opt.step()
        sched.step()

        if step % 20 == 0 or step == kl_steps:
            val_kl, val_t1 = _eval_val()
            mark = ""
            if val_kl < best_kl:
                best_kl = val_kl
                best_snap = {i: p.detach().cpu().clone() for i, p in enumerate(trainable)}
                mark = " *BEST*"
            _log(f"KL-QAD step {step}/{kl_steps}: train_kl={tr_kl:.5f}, val_kl={val_kl:.5f}, val_top1={val_t1*100:.2f}%{mark}")

    # Restore best checkpoint before export
    with torch.no_grad():
        for i, p in enumerate(trainable):
            p.copy_(best_snap[i].to(dev))

    _export(layers, final_norm_p)
    idx.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Clean-room GSQ-RCO + KL-QAD for Muse-Glimmer-1.5-30B")
    p.add_argument("--model", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["w5", "lut16"], default="w5")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--n-calib", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--gsq-steps", type=int, default=100)
    p.add_argument("--gsq-lr", type=float, default=0.05)
    p.add_argument("--w8-budget-frac", type=float, default=0.15)
    p.add_argument("--skip-kl", action="store_true")
    p.add_argument("--kl-n-seqs", type=int, default=256)
    p.add_argument("--kl-steps", type=int, default=120)
    p.add_argument("--kl-lr", type=float, default=1e-4)
    p.add_argument("--teacher-cache", default=None, help="Shared teacher top-64 cache .pt path")
    args = p.parse_args()

    model_dir = Path(args.model)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())["text_config"]

    props = torch.cuda.get_device_properties(0)
    _log(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GiB), 52 layers, mode={args.mode}")

    sens = run_stage1_gsq(
        model_dir=model_dir,
        work_dir=work_dir,
        cfg=cfg,
        mode=args.mode,
        n_calib=args.n_calib,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        gsq_steps=args.gsq_steps,
        gsq_lr=args.gsq_lr,
    )
    w8_chosen = select_rco_allocation(sens, args.w8_budget_frac)
    _log(f"RCO allocation (budget={args.w8_budget_frac}): {len(w8_chosen)} w8g32, {len(sens) - len(w8_chosen)} {args.mode}")

    run_kl_qad_and_export(
        model_dir=model_dir,
        work_dir=work_dir,
        out_path=Path(args.out),
        cfg=cfg,
        mode=args.mode,
        w8_chosen=w8_chosen,
        skip_kl=args.skip_kl,
        kl_n_seqs=args.kl_n_seqs,
        kl_steps=args.kl_steps,
        kl_lr=args.kl_lr,
        seq_len=args.seq_len,
        teacher_cache=Path(args.teacher_cache) if args.teacher_cache else None,
    )


if __name__ == "__main__":
    main()
