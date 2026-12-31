# SPDX-License-Identifier: GPL-3.0-only
"""Shared pure-PyTorch Mistral 5 / NemoChonk-Nano-95B utilities for Colab G4.

Reads Mistral consolidated safetensors (`params.json`, `tekken.json`,
`consolidated.safetensors.index.json`, `consolidated-*.safetensors`) directly
without requiring external model-repo PRs. Provides:
  - Exact LUT16-G32 (sign-magnitude nibbles matching `csrc/moe/w4_lut16.h`),
    symmetric W4-G32, symmetric W8-G32, OCP MXFP4, and MXFP8 encode/decode.
  - Exact pure-PyTorch NemoChonk decoder block (GDN chunked WY-form Householder
    DeltaProduct, Sparse MQA exact causal for T <= 2048, WideResidualConnection,
    ClampedReLU2 FFN, Latent MoE with native MXFP4 routed experts).
  - Exact pure-PyTorch Mistral5MTP single-layer drafter matching vLLM's
    `Mistral5MTPDecoderLayer` (shortcut from pre-attention residual).
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

# Exact BF16-rounded 16-level symmetric Lloyd-Max Gaussian codebook from
# csrc/moe/w4_lut16.h, indexed by sign-magnitude nibble:
#   bit 3 (0x8) = sign (1 = negative), bits 0..2 = magnitude index 0..7.
LUT16_MAG_F32 = (
    0.04345703125,  # 0x3D32
    0.1328125,      # 0x3E08
    0.2314453125,   # 0x3E6D
    0.3359375,      # 0x3EAC
    0.453125,       # 0x3EE8
    0.58984375,     # 0x3F17
    0.7578125,      # 0x3F42
    1.0,            # 0x3F80
)
LUT16_SIGNMAG_F32 = LUT16_MAG_F32 + tuple(-v for v in LUT16_MAG_F32)

# Ordered [-1.0 .. +1.0] codebook and mapping to sign-magnitude nibble codes.
LUT16_ORDERED_F32 = tuple(-v for v in reversed(LUT16_MAG_F32)) + LUT16_MAG_F32
LUT16_ORDERED_TO_NIBBLE = (15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7)

FP4_E2M1_F32 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

GROUP_SIZE = 32

_FP4_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}
_LUT16_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}
_W5_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}


def _fp4_table(device: torch.device) -> torch.Tensor:
    t = _FP4_TABLE_CACHE.get(device)
    if t is None:
        t = torch.tensor(FP4_E2M1_F32, dtype=torch.bfloat16, device=device)
        _FP4_TABLE_CACHE[device] = t
    return t


def _lut16_table(device: torch.device) -> torch.Tensor:
    t = _LUT16_TABLE_CACHE.get(device)
    if t is None:
        t = torch.tensor(LUT16_SIGNMAG_F32, dtype=torch.float32, device=device)
        _LUT16_TABLE_CACHE[device] = t
    return t


def _w5_shifts(device: torch.device) -> torch.Tensor:
    t = _W5_SHIFTS_CACHE.get(device)
    if t is None:
        t = torch.arange(8, dtype=torch.uint8, device=device)
        _W5_SHIFTS_CACHE[device] = t
    return t


@dataclass(frozen=True)
class BlockSpec:
    index: int       # vLLM model.layers.{index}
    kind: str        # 'M' (GDN) or '*' (Sparse MQA)
    attn: int        # consolidated layers.{attn}
    ffn: int | None  # consolidated layers.{ffn} or None
    ffn_kind: str | None  # '-' (dense) or 'E' (MoE) or None


def parse_hybrid_pattern(pattern: str) -> list[BlockSpec]:
    blocks: list[BlockSpec] = []
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        assert ch in ("M", "*"), f"unexpected char {ch!r} at {i}"
        attn = i
        ffn = None
        ffn_kind = None
        if i + 1 < n and pattern[i + 1] in ("-", "E"):
            ffn = i + 1
            ffn_kind = pattern[i + 1]
            i += 2
        else:
            i += 1
        blocks.append(BlockSpec(len(blocks), ch, attn, ffn, ffn_kind))
    return blocks


class CheckpointReader:
    """Lazy reader over Mistral consolidated safetensors shards."""

    def __init__(self, model_dir: str | Path) -> None:
        self.root = Path(model_dir)
        self.params = json.loads((self.root / "params.json").read_text())
        idx = json.loads((self.root / "consolidated.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._handles: dict[str, object] = {}

    def _handle(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            if len(self._handles) >= 2:
                self._handles.clear()
            h = safe_open(str(self.root / shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return h

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        t = self._handle(self.weight_map[name]).get_tensor(name)
        return t.to(device) if str(device) != "cpu" else t

    def get_dequant_bf16(self, stem: str, device: str | torch.device = "cuda") -> torch.Tensor:
        """Load `{stem}.weight` (BF16 or MXFP8 with qscale_weight/weight_scale) as BF16."""
        w = self.get(f"{stem}.weight", device=device)
        if w.dtype == torch.bfloat16:
            return w
        if w.dtype == torch.float8_e4m3fn:
            if self.has(f"{stem}.qscale_weight"):
                s = self.get(f"{stem}.qscale_weight", device=device)
                return dequant_mxfp8(w, s)
            if self.has(f"{stem}.weight_scale"):
                s = self.get(f"{stem}.weight_scale", device=device)
                return dequant_mxfp8(w, s)
            return w.to(torch.bfloat16)
        if w.dtype == torch.uint8 and self.has(f"{stem}.weight_scale"):
            s = self.get(f"{stem}.weight_scale", device=device)
            return dequant_mxfp4(w, s)
        return w.to(torch.bfloat16)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]


def dequant_mxfp8(w_fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """e4m3 [N, K] + (f32 or uint8 e8m0) [N, K/32] -> bf16 [N, K]."""
    if scales.dtype == torch.uint8:
        sf = torch.ldexp(
            torch.ones(scales.shape, dtype=torch.float32, device=scales.device),
            scales.to(torch.int32) - 127,
        )
        sf = torch.where(scales == 0, torch.zeros_like(sf), sf)
    else:
        sf = scales.float()
    n, k = w_fp8.shape
    g = k // sf.shape[1]
    return (w_fp8.float().reshape(n, sf.shape[1], g) * sf.unsqueeze(-1)).reshape(n, k).to(
        torch.bfloat16
    )


def dequant_mxfp4(w_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Packed OCP MXFP4 uint8 [..., K/2] + e8m0 uint8 [..., K/32] -> bf16 [..., K]."""
    table = _fp4_table(w_u8.device)
    lo = table[(w_u8 & 0x0F).long()]
    hi = table[((w_u8 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).flatten(-2)
    # Exact IEEE-754 BF16 e8m0 exponent bit-shift: 0 -> 0.0, e in 1..254 -> 2^(e - 127)
    sf = (scales_u8.to(torch.int16) << 7).view(torch.bfloat16)
    return (vals.unflatten(-1, (scales_u8.shape[-1], 32)) * sf.unsqueeze(-1)).flatten(-2)


def pack_lut16_nibbles(ordered_idx: torch.Tensor) -> torch.Tensor:
    """ordered_idx in 0..15 [N, K] -> packed sign-magnitude uint8 [N, K/2]."""
    lut = torch.tensor(LUT16_ORDERED_TO_NIBBLE, dtype=torch.uint8, device=ordered_idx.device)
    nib = lut[ordered_idx.long()]
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()


def dequant_lut16(w_u8: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Exact bit-for-bit reference matching `torch.ops.strix.lut16_dequant`."""
    table = _lut16_table(w_u8.device)
    lo = table[(w_u8 & 0x0F).long()]
    hi = table[((w_u8 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).flatten(-2)
    sf = scales_bf16.float()
    return (vals.unflatten(-1, (sf.shape[-1], GROUP_SIZE)) * sf.unsqueeze(-1)).flatten(-2).to(
        torch.bfloat16
    )


def pack_w8g32(q_signed: torch.Tensor) -> torch.Tensor:
    """Signed int8 in [-128..127] -> uint8b128 (q + 128)."""
    return (q_signed.clamp(-128, 127).to(torch.int16) + 128).to(torch.uint8).contiguous()


def dequant_w8g32(w_u8: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    q = w_u8.to(torch.int16) - 128
    sf = scales_bf16.float()
    return (
        q.float().unflatten(-1, (sf.shape[-1], GROUP_SIZE)) * sf.unsqueeze(-1)
    ).flatten(-2).to(torch.bfloat16)


def pack_w5g32(q_signed: torch.Tensor) -> torch.Tensor:
    """Signed int5 in [-16..15] [N, K] (K % 8 == 0) -> packed uint8 [N, K*5//8].

    Stores unsigned u = q + 16 in 0..31:
      - low 4 bits of all 8 values in 4 bytes (lo nibble even, hi nibble odd)
      - high 1 bit of all 8 values in 1 byte (bit j = high bit of elem j)
    Total 5 bytes per 8 weights (40 bits), trivially vectorizable on wave32.
    """
    n, k = q_signed.shape
    assert k % 8 == 0
    u = (q_signed.clamp(-16, 15).to(torch.int16) + 16).to(torch.uint8).reshape(n, k // 8, 8)
    lo = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)  # [N, K/8, 4]
    hi = torch.zeros((n, k // 8, 1), dtype=torch.uint8, device=u.device)
    for j in range(8):
        hi[..., 0] |= ((u[..., j] >> 4) & 1) << j
    return torch.cat([lo, hi], dim=-1).reshape(n, (k // 8) * 5).contiguous()


def dequant_w5g32(w_u8: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Unpack W5A16-G32 uint8 [N, K*5//8] + bf16 [N, K/32] -> bf16 [N, K]."""
    n, nb = w_u8.shape
    assert nb % 5 == 0
    g8 = nb // 5
    k = g8 * 8
    blk = w_u8.reshape(n, g8, 5)
    lo_bytes = blk[..., :4]
    hi_byte = blk[..., 4]
    lo = torch.stack((lo_bytes & 0x0F, (lo_bytes >> 4) & 0x0F), dim=-1).reshape(n, g8, 8)
    hi = ((hi_byte.unsqueeze(-1) >> _w5_shifts(w_u8.device)) & 1) << 4
    q = (lo | hi).to(torch.int16) - 16
    sf = scales_bf16.float()
    return (
        q.float().reshape(n, k // GROUP_SIZE, GROUP_SIZE) * sf.unsqueeze(-1)
    ).reshape(n, k).to(torch.bfloat16)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(w.dtype) * w


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0, round_clamp: bool = False) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_clamp:
        c = c.to(x.dtype).float()
    return c.relu().square().to(x.dtype)


def wide_read_norm(
    streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    # streams: [B, T, 3, D]
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype)
    mixed = torch.einsum("s,btsd->btd", factors, streams)
    return rms_norm(mixed, norm_w, eps)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    write = (2.0 * torch.sigmoid(write_logit.float())).to(streams.dtype).view(1, 1, -1, 1)
    ret = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).to(streams.dtype).view(
        1, 1, -1, 1
    )
    return streams * ret + update.to(streams.dtype).unsqueeze(-2) * write


def chunk_gated_delta_rule_pt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Pure-PyTorch WY-representation chunked Gated DeltaRule (autograd-safe).

    Inputs (after expanding Householder updates into time):
      q: [B, L, H, K], k: [B, L, H, K], v: [B, L, H, V]
      g: [B, L, H] (log decay <= 0), beta: [B, L, H] in (0, 1).
    Applies L2-norm to q and k and scales q by K^-0.5, matching FLA's
    `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)`.
    Returns [B, L, H, V] in float32.
    """
    B, L, H, K = q.shape
    V = v.shape[-1]
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    Lp = q.shape[1]
    nc = Lp // chunk_size

    # Transpose to [B, H, nc, C, D]
    qf = F.normalize(q.float(), p=2, dim=-1) * (K ** -0.5)
    kf = F.normalize(k.float(), p=2, dim=-1)
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    qf = qf.transpose(1, 2).reshape(B, H, nc, chunk_size, K)
    kf = kf.transpose(1, 2).reshape(B, H, nc, chunk_size, K)
    vf = vf.transpose(1, 2).reshape(B, H, nc, chunk_size, V)
    gf = gf.transpose(1, 2).reshape(B, H, nc, chunk_size)
    bf = bf.transpose(1, 2).reshape(B, H, nc, chunk_size)

    g_cum = gf.cumsum(dim=-1)  # [B, H, nc, C]
    k_beta = kf * bf.unsqueeze(-1)
    v_beta = vf * bf.unsqueeze(-1)

    # Strictly lower-triangular transition matrix within each chunk:
    # A[i, j] = beta_i * exp(g_cum[i] - g_cum[j]) * <k_i, k_j> for j < i
    decay_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    tril_strict = torch.tril(
        torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device), diagonal=-1
    )
    tril_incl = torch.tril(
        torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device), diagonal=0
    )
    kk = torch.matmul(k_beta, kf.transpose(-1, -2)) * torch.exp(decay_diff)
    kk = kk.masked_fill(~tril_strict, 0.0)

    # Solve (I + kk) X = I via triangular solve (exact, fast, differentiable).
    eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
    inv = torch.linalg.solve_triangular(
        eye + kk, eye.expand_as(kk), upper=False, unitriangular=True
    )

    # u = inv @ v_beta, w = inv @ (k_beta * exp(g_cum))
    u = torch.matmul(inv, v_beta)  # [B, H, nc, C, V]
    w = torch.matmul(inv, k_beta * torch.exp(g_cum).unsqueeze(-1))  # [B, H, nc, C, K]

    # Intra-chunk causal attention matrix: q_i * k_j * exp(g_cum[i] - g_cum[j])
    qk = torch.matmul(qf, kf.transpose(-1, -2)) * torch.exp(decay_diff)
    qk = qk.masked_fill(~tril_incl, 0.0)

    # Inter-chunk recurrence over nc chunks (S: [B, H, K, V]).
    S = torch.zeros((B, H, K, V), dtype=torch.float32, device=q.device)
    outs = []
    for c in range(nc):
        qc = qf[:, :, c]          # [B, H, C, K]
        kc = kf[:, :, c]          # [B, H, C, K]
        uc = u[:, :, c]           # [B, H, C, V]
        wc = w[:, :, c]           # [B, H, C, K]
        gc = g_cum[:, :, c]       # [B, H, C]

        v_new = uc - torch.matmul(wc, S)  # [B, H, C, V]
        o_inter = torch.matmul(qc * torch.exp(gc).unsqueeze(-1), S)
        o_intra = torch.matmul(qk[:, :, c], v_new)
        outs.append(o_inter + o_intra)

        g_last = gc[:, :, -1:]  # [B, H, 1]
        k_decay = kc * torch.exp((g_last - gc).clamp(max=0.0)).unsqueeze(-1)
        S = S * torch.exp(g_last).unsqueeze(-1) + torch.matmul(k_decay.transpose(-1, -2), v_new)

    out = torch.stack(outs, dim=2).reshape(B, H, Lp, V).transpose(1, 2)
    return out[:, :L]


def load_tekken_tokenizer(model_dir: str | Path):
    """Load NemoChonk's Tekken tokenizer via mistral_common."""
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(Path(model_dir) / "tekken.json"))
    return tok.instruct_tokenizer.tokenizer


class _FrozenMXFP4ExpertsFn(torch.autograd.Function):
    """Memory-exact analytical autograd for frozen MXFP4 routed experts (O(1) VRAM)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_q: torch.Tensor,
        w1_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        clamp_scale: float,
    ) -> torch.Tensor:
        N, D = x.shape
        out = torch.zeros((N, D), dtype=torch.float32, device=x.device)
        flat_ids = topk_ids.reshape(-1)
        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand_as(topk_ids).reshape(-1)
        flat_w = topk_weights.reshape(-1)
        order = torch.argsort(flat_ids)
        s_ids = flat_ids[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]
        uniq, counts = torch.unique_consecutive(s_ids, return_counts=True)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        uniq_list = uniq.tolist()
        off_list = offsets.tolist()
        for idx, e in enumerate(uniq_list):
            lo, hi = off_list[idx], off_list[idx + 1]
            toks = s_tok[lo:hi]
            w_e = s_w[lo:hi].unsqueeze(-1)
            xe = x[toks]
            w1 = dequant_mxfp4(w1_q[e], w1_s[e])
            h = clamped_relu2(F.linear(xe, w1), clamp_scale, round_clamp=True)
            w2 = dequant_mxfp4(w2_q[e], w2_s[e])
            y = F.linear(h, w2).float()
            out.index_add_(0, toks, y * w_e)
        ctx.save_for_backward(x, order, s_tok, s_w, w1_q, w1_s, w2_q, w2_s)
        ctx.uniq_list = uniq_list
        ctx.off_list = off_list
        ctx.clamp_scale = clamp_scale
        ctx.topk_shape = topk_weights.shape
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, order, s_tok, s_w, w1_q, w1_s, w2_q, w2_s = ctx.saved_tensors
        uniq_list = ctx.uniq_list
        off_list = ctx.off_list
        clamp_scale = ctx.clamp_scale
        dev_ctx = torch.cuda.device(x.device) if x.device.type == "cuda" else contextlib.nullcontext()
        with dev_ctx:
            grad_out_f32 = grad_out.float()
            grad_x = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
            need_w_grad = ctx.needs_input_grad[2]
            grad_s_w = torch.zeros_like(s_w) if need_w_grad else None
            inv_s = 1.0 / clamp_scale
            for idx, e in enumerate(uniq_list):
                lo, hi = off_list[idx], off_list[idx + 1]
                toks = s_tok[lo:hi]
                w1 = dequant_mxfp4(w1_q[e], w1_s[e])
                w2 = dequant_mxfp4(w2_q[e], w2_s[e])
                z = F.linear(x[toks], w1)
                t = torch.tanh(z.float() * inv_s)
                r = (clamp_scale * t).to(x.dtype).float().relu()
                h = r.square().to(x.dtype)
                g_y = grad_out_f32[toks]
                we = s_w[lo:hi]
                if need_w_grad:
                    grad_s_w[lo:hi] = (g_y * F.linear(h, w2).float()).sum(dim=-1)
                g_h = F.linear((g_y * we.unsqueeze(-1)).to(x.dtype), w2.t())
                g_z = (g_h.float() * (2.0 * r) * (1.0 - t.square())).to(x.dtype)
                grad_x.index_add_(0, toks, F.linear(g_z, w1.t()).float())
            grad_x = grad_x.to(x.dtype)
            grad_topk_weights = None
            if need_w_grad:
                grad_flat_w = torch.empty_like(s_w)
                grad_flat_w[order] = grad_s_w
                grad_topk_weights = grad_flat_w.view(ctx.topk_shape)
        return grad_x, None, grad_topk_weights, None, None, None, None, None


class RoutedMXFP4Experts(nn.Module):
    """Frozen native MXFP4 routed experts for one MoE layer (512 experts, top-10)."""

    def __init__(
        self,
        w1_q: torch.Tensor | None,
        w1_s: torch.Tensor | None,
        w2_q: torch.Tensor | None,
        w2_s: torch.Tensor | None,
        clamp_scale: float = 16.0,
        w1_bf16: torch.Tensor | None = None,
        w2_bf16: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("w1_q", w1_q, persistent=False)
        self.register_buffer("w1_s", w1_s, persistent=False)
        self.register_buffer("w2_q", w2_q, persistent=False)
        self.register_buffer("w2_s", w2_s, persistent=False)
        self.register_buffer("w1_bf16", w1_bf16, persistent=False)
        self.register_buffer("w2_bf16", w2_bf16, persistent=False)
        self.clamp_scale = clamp_scale

    @classmethod
    def from_checkpoint(
        cls,
        reader: CheckpointReader,
        prefix: str,
        num_experts: int,
        device: torch.device,
        predequant_bf16: bool = False,
    ) -> "RoutedMXFP4Experts":
        w1_q = torch.stack(
            [reader.get(f"{prefix}.experts.{e}.w1.weight") for e in range(num_experts)], dim=0
        ).to(device)
        w1_s = torch.stack(
            [reader.get(f"{prefix}.experts.{e}.w1.weight_scale") for e in range(num_experts)],
            dim=0,
        ).to(device)
        w2_q = torch.stack(
            [reader.get(f"{prefix}.experts.{e}.w2.weight") for e in range(num_experts)], dim=0
        ).to(device)
        w2_s = torch.stack(
            [reader.get(f"{prefix}.experts.{e}.w2.weight_scale") for e in range(num_experts)],
            dim=0,
        ).to(device)
        if predequant_bf16:
            # 512 experts in BF16 = ~6 GiB VRAM; skips 512x dequant_mxfp4 per step!
            w1_bf = torch.empty((num_experts, w1_q.shape[1], w1_q.shape[2] * 2), dtype=torch.bfloat16, device=device)
            w2_bf = torch.empty((num_experts, w2_q.shape[1], w2_q.shape[2] * 2), dtype=torch.bfloat16, device=device)
            for e in range(num_experts):
                w1_bf[e] = dequant_mxfp4(w1_q[e], w1_s[e])
                w2_bf[e] = dequant_mxfp4(w2_q[e], w2_s[e])
            return cls(None, None, None, None, w1_bf16=w1_bf, w2_bf16=w2_bf)
        return cls(w1_q, w1_s, w2_q, w2_s)

    def forward(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        # x: [N, 768] bf16, topk_ids: [N, 10] int64, topk_weights: [N, 10] f32
        if self.w1_bf16 is None and torch.is_grad_enabled() and (x.requires_grad or topk_weights.requires_grad):
            return _FrozenMXFP4ExpertsFn.apply(
                x, topk_ids, topk_weights, self.w1_q, self.w1_s, self.w2_q, self.w2_s, self.clamp_scale
            )
        N, D = x.shape
        flat_ids = topk_ids.reshape(-1)
        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand_as(topk_ids).reshape(-1)
        flat_w = topk_weights.reshape(-1)
        order = torch.argsort(flat_ids)
        s_ids = flat_ids[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]
        uniq, counts = torch.unique_consecutive(s_ids, return_counts=True)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        off_list = offsets.tolist()
        out = torch.zeros((N, D), dtype=torch.float32, device=x.device)
        uniq_list = uniq.tolist()
        use_bf = self.w1_bf16 is not None
        for idx, e in enumerate(uniq_list):
            lo, hi = off_list[idx], off_list[idx + 1]
            toks = s_tok[lo:hi]
            w_e = s_w[lo:hi].unsqueeze(-1)
            xe = x[toks]
            w1 = self.w1_bf16[e] if use_bf else dequant_mxfp4(self.w1_q[e], self.w1_s[e])
            h = clamped_relu2(F.linear(xe, w1), self.clamp_scale, round_clamp=True)
            w2 = self.w2_bf16[e] if use_bf else dequant_mxfp4(self.w2_q[e], self.w2_s[e])
            y = F.linear(h, w2).float()
            out.index_add_(0, toks, y * w_e)
        return out.to(x.dtype)


def sigmoid_bias_route(
    logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    topk: int = 10,
    routed_scale: float = 3.16,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = logits.float().sigmoid()
    keys = scores if router_biases is None else (scores + router_biases.float())
    ids = torch.argsort(keys, dim=-1, descending=True, stable=True)[:, :topk]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
    return weights, ids


class NemoChonkBlock(nn.Module):
    """One pure-PyTorch NemoChonk decoder block (attention + optional FFN/MoE)."""

    def __init__(
        self,
        spec: BlockSpec,
        reader: CheckpointReader,
        device: torch.device,
        predequant_experts: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        p = reader.params
        self.eps = float(p.get("norm_eps", 1e-5))
        self.clamp_scale = float(p.get("squared_relu_tanh_clamp_scale", 16.0))
        self.max_forget = float(
            p.get("residual", {}).get("wide_residual", {}).get("retention", {}).get("max_forget", 0.1)
        )
        a = spec.attn

        # Wide residual + attention norm
        self.attn_read = nn.Parameter(
            reader.get(f"layers.{a}.attention_connection.reader.read_logit", device).float(),
            requires_grad=False,
        )
        self.attn_write = nn.Parameter(
            reader.get(f"layers.{a}.attention_connection.writer.write_logit", device).float(),
            requires_grad=False,
        )
        self.attn_ret = nn.Parameter(
            reader.get(
                f"layers.{a}.attention_connection.writer.discount.retention_logit", device
            ).float(),
            requires_grad=False,
        )
        self.input_layernorm = nn.Parameter(
            reader.get(f"layers.{a}.attention_norm.weight", device).to(torch.bfloat16),
            requires_grad=False,
        )

        # Quantizable dense projections live in `self.linears` keyed by vLLM suffix.
        self.linears = nn.ModuleDict()

        if spec.kind == "M":
            gdp = p["gdp"]
            self.n_qk_heads = int(gdp["n_qk_heads"])
            self.n_v_heads = int(gdp["n_v_heads"])
            self.head_k_dim = int(gdp["qk_head_dim"])
            self.head_v_dim = int(gdp["v_head_dim"])
            self.num_hh = int(gdp["num_householder"])
            self.conv_k = int(gdp["conv_kernel_size"])

            wq = reader.get_dequant_bf16(f"layers.{a}.attention.wq", device)
            wk = reader.get_dequant_bf16(f"layers.{a}.attention.wk", device)
            wv = reader.get_dequant_bf16(f"layers.{a}.attention.wv", device)
            wg = reader.get_dequant_bf16(f"layers.{a}.attention.wo_gate", device)
            self._add_linear("self_attn.wqkv_gate", torch.cat([wq, wk, wv, wg], dim=0))
            self._add_linear(
                "self_attn.o_proj", reader.get_dequant_bf16(f"layers.{a}.attention.wo", device)
            )
            self.register_buffer(
                "w_decay", reader.get_dequant_bf16(f"layers.{a}.attention.w_decay", device)
            )
            self.register_buffer(
                "w_beta", reader.get_dequant_bf16(f"layers.{a}.attention.w_beta", device)
            )
            self.register_buffer(
                "A_log", reader.get(f"layers.{a}.attention.decay.A_log", device).float()
            )
            self.register_buffer(
                "dt_bias", reader.get(f"layers.{a}.attention.decay.dt_bias", device).float()
            )
            qc = reader.get(f"layers.{a}.attention.q_conv1d.weight", device).to(torch.bfloat16)
            kc = reader.get(f"layers.{a}.attention.k_conv1d.weight", device).to(torch.bfloat16)
            vc = reader.get(f"layers.{a}.attention.v_conv1d.weight", device).to(torch.bfloat16)
            self.register_buffer("conv1d_w", torch.cat([qc, kc, vc], dim=0))  # [C, 1, 4] or [C, 4]
            self.o_norm_w = nn.Parameter(
                reader.get(f"layers.{a}.attention.o_norm.weight", device).to(torch.bfloat16),
                requires_grad=False,
            )
        else:
            self.n_heads = int(p["n_heads"])
            self.n_kv_heads = int(p["n_kv_heads"])
            self.head_dim = int(p["head_dim"])
            wq = reader.get_dequant_bf16(f"layers.{a}.attention.wq", device)
            wk = reader.get_dequant_bf16(f"layers.{a}.attention.wk", device)
            wv = reader.get_dequant_bf16(f"layers.{a}.attention.wv", device)
            self._add_linear("self_attn.qkv_proj", torch.cat([wq, wk, wv], dim=0))
            self._add_linear(
                "self_attn.o_proj", reader.get_dequant_bf16(f"layers.{a}.attention.wo", device)
            )

        # FFN / MoE sublayer
        if spec.ffn is not None:
            f = spec.ffn
            # In NemoChonk consolidated shards, MoE FFN weights live under the
            # attention sublayer index `a` (e.g. layers.5.*), while dense FFN
            # weights live under `f` (e.g. layers.1.*).
            if spec.ffn_kind == "E":
                f_idx = a if reader.has(f"layers.{a}.gate.weight") else f
            else:
                f_idx = f
            self.ffn_read = nn.Parameter(
                reader.get(f"layers.{f_idx}.ffn_connection.reader.read_logit", device).float(),
                requires_grad=False,
            )
            self.ffn_write = nn.Parameter(
                reader.get(f"layers.{f_idx}.ffn_connection.writer.write_logit", device).float(),
                requires_grad=False,
            )
            self.ffn_ret = nn.Parameter(
                reader.get(
                    f"layers.{f_idx}.ffn_connection.writer.discount.retention_logit", device
                ).float(),
                requires_grad=False,
            )
            self.post_attention_layernorm = nn.Parameter(
                reader.get(f"layers.{f_idx}.ffn_norm.weight", device).to(torch.bfloat16),
                requires_grad=False,
            )
            if spec.ffn_kind == "-":
                self._add_linear(
                    "mlp.w1", reader.get_dequant_bf16(f"layers.{f_idx}.ffn.ffn.w1", device)
                )
                self._add_linear(
                    "mlp.w2", reader.get_dequant_bf16(f"layers.{f_idx}.ffn.ffn.w2", device)
                )
            else:
                m_idx = f_idx
                self.moe_sub_idx = m_idx
                sc_key = (
                    f"layers.{m_idx}.shortcut_moe_reader.read_logit"
                    if reader.has(f"layers.{m_idx}.shortcut_moe_reader.read_logit")
                    else f"layers.{m_idx}.shortcut_moe_connection.reader.read_logit"
                )
                self.shortcut_read = nn.Parameter(
                    reader.get(sc_key, device).float(),
                    requires_grad=False,
                )
                self.shortcut_norm = nn.Parameter(
                    reader.get(f"layers.{m_idx}.shortcut_moe_pre_norm.weight", device).to(
                        torch.bfloat16
                    ),
                    requires_grad=False,
                )
                self.routed_norm = nn.Parameter(
                    reader.get(f"layers.{m_idx}.routed_expert_norm.weight", device).to(
                        torch.bfloat16
                    ),
                    requires_grad=False,
                )
                self.register_buffer(
                    "gate_w", reader.get_dequant_bf16(f"layers.{m_idx}.gate", device)
                )
                rb_key = f"layers.{m_idx}.router_biases"
                self.register_buffer(
                    "router_biases",
                    reader.get(rb_key, device).float() if reader.has(rb_key) else None,
                )
                self.routed_scale = float(p["moe"]["routed_scale"])
                self.topk = int(p["moe"]["num_experts_per_tok"])
                self._add_linear(
                    "mlp.routed_expert_down_proj",
                    reader.get_dequant_bf16(f"layers.{m_idx}.routed_expert_down_proj", device),
                )
                self._add_linear(
                    "mlp.routed_expert_up_proj",
                    reader.get_dequant_bf16(f"layers.{m_idx}.routed_expert_up_proj", device),
                )
                self._add_linear(
                    "mlp.shared_experts.w1",
                    reader.get_dequant_bf16(f"layers.{m_idx}.shared_experts.w1", device),
                )
                self._add_linear(
                    "mlp.shared_experts.w2",
                    reader.get_dequant_bf16(f"layers.{m_idx}.shared_experts.w2", device),
                )
                self.experts = RoutedMXFP4Experts.from_checkpoint(
                    reader,
                    f"layers.{m_idx}",
                    int(p["moe"]["num_experts"]),
                    device,
                    predequant_bf16=predequant_experts,
                )

    def _add_linear(self, name: str, weight_bf16: torch.Tensor) -> None:
        lin = nn.Linear(
            weight_bf16.shape[1],
            weight_bf16.shape[0],
            bias=False,
            device=weight_bf16.device,
            dtype=torch.bfloat16,
        )
        lin.weight.data.copy_(weight_bf16)
        lin.weight.requires_grad_(False)
        self.linears[name.replace(".", "__")] = lin

    def get_linear(self, name: str) -> nn.Module:
        return self.linears[name.replace(".", "__")]

    def set_linear(self, name: str, mod: nn.Module) -> None:
        self.linears[name.replace(".", "__")] = mod

    def _run_gdp(self, normed: torch.Tensor) -> torch.Tensor:
        B, T, _ = normed.shape
        q_dim = self.n_qk_heads * self.head_k_dim
        k_dim = q_dim * self.num_hh
        out_dim = self.n_v_heads * self.head_v_dim
        v_dim = out_dim * self.num_hh

        proj = self.get_linear("self_attn.wqkv_gate")(normed)
        mixed_qkv, gate = proj.split([q_dim + k_dim + v_dim, out_dim], dim=-1)

        # Causal depthwise conv1d + SiLU
        cw = self.conv1d_w
        if cw.dim() == 2:
            cw = cw.unsqueeze(1)
        x_c = mixed_qkv.transpose(1, 2)  # [B, C, T]
        x_c = F.pad(x_c, (self.conv_k - 1, 0))
        mixed_qkv = F.silu(F.conv1d(x_c, cw, groups=cw.shape[0])).transpose(1, 2)

        q, k, v = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
        q = q.view(B, T, self.n_qk_heads, self.head_k_dim)
        k = k.view(B, T, self.n_qk_heads, self.num_hh, self.head_k_dim)
        v = v.view(B, T, self.n_v_heads, self.num_hh, self.head_v_dim)

        decay_logits = F.linear(normed, self.w_decay)  # [B, T, H]
        beta_logits = F.linear(normed, self.w_beta).view(B, T, self.n_v_heads, self.num_hh)
        g = -self.A_log.exp() * F.softplus(decay_logits.float() + self.dt_bias)
        beta = beta_logits.float().sigmoid()

        # Expand 3 Householder updates along time
        q_exp = q.new_zeros(B, T, self.num_hh, self.n_qk_heads, self.head_k_dim)
        q_exp[:, :, -1] = q
        g_exp = g.new_zeros(B, T, self.num_hh, self.n_v_heads)
        g_exp[:, :, 0] = g
        k_exp = k.transpose(2, 3)  # [B, T, U, H, K]
        v_exp = v.transpose(2, 3)  # [B, T, U, H, V]
        b_exp = beta.transpose(2, 3)  # [B, T, U, H]

        y = chunk_gated_delta_rule_pt(
            q_exp.reshape(B, T * self.num_hh, self.n_qk_heads, self.head_k_dim),
            k_exp.reshape(B, T * self.num_hh, self.n_qk_heads, self.head_k_dim),
            v_exp.reshape(B, T * self.num_hh, self.n_v_heads, self.head_v_dim),
            g_exp.reshape(B, T * self.num_hh, self.n_v_heads),
            b_exp.reshape(B, T * self.num_hh, self.n_v_heads),
        )
        y = y[:, self.num_hh - 1 :: self.num_hh].reshape(B, T, out_dim)

        # Grouped gated RMSNorm (group_size = head_v_dim = 64, norm_before_gate=False)
        yg = y.view(B, T, self.n_v_heads, self.head_v_dim)
        gg = gate.view(B, T, self.n_v_heads, self.head_v_dim)
        yg = yg * F.silu(gg.float())
        inv = torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y_norm = (yg * inv).reshape(B, T, out_dim).to(torch.bfloat16) * self.o_norm_w
        return self.get_linear("self_attn.o_proj")(y_norm)

    def _run_sparse_mqa(self, normed: torch.Tensor) -> torch.Tensor:
        B, T, _ = normed.shape
        assert T <= 2048, "exact causal MQA assumes T <= dsa.topk (2048)"
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        qkv = self.get_linear("self_attn.qkv_proj")(normed)
        q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True, scale=self.head_dim ** -0.5
        )
        attn = attn.transpose(1, 2).reshape(B, T, q_dim)
        return self.get_linear("self_attn.o_proj")(attn)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: [B, T, 3, D]
        dev_ctx = (
            torch.cuda.device(streams.device)
            if streams.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with dev_ctx:
            normed = wide_read_norm(streams, self.attn_read, self.input_layernorm, self.eps)
            shortcut = None
            if self.spec.ffn_kind == "E":
                shortcut = wide_read_norm(streams, self.shortcut_read, self.shortcut_norm, self.eps)

            attn_out = self._run_gdp(normed) if self.spec.kind == "M" else self._run_sparse_mqa(normed)
            streams = wide_write(streams, attn_out, self.attn_write, self.attn_ret, self.max_forget)

            if self.spec.ffn is None:
                return streams

            ffn_in = wide_read_norm(streams, self.ffn_read, self.post_attention_layernorm, self.eps)
            if self.spec.ffn_kind == "-":
                h = clamped_relu2(self.get_linear("mlp.w1")(ffn_in), self.clamp_scale)
                update = self.get_linear("mlp.w2")(h)
            else:
                assert shortcut is not None
                B, T, D = shortcut.shape
                sc_flat = shortcut.reshape(B * T, D)
                routed_in = self.get_linear("mlp.routed_expert_down_proj")(sc_flat)
                gate_logits = F.linear(sc_flat, self.gate_w)
                tw, tids = sigmoid_bias_route(
                    gate_logits, self.router_biases, topk=self.topk, routed_scale=self.routed_scale
                )
                routed = self.experts(routed_in, tids, tw)
                routed = rms_norm(routed, self.routed_norm, self.eps)
                routed = self.get_linear("mlp.routed_expert_up_proj")(routed).reshape(B, T, D)

                sh_h = clamped_relu2(self.get_linear("mlp.shared_experts.w1")(ffn_in), self.clamp_scale)
                shared = self.get_linear("mlp.shared_experts.w2")(sh_h)
                update = routed + shared
            return wide_write(streams, update, self.ffn_write, self.ffn_ret, self.max_forget)


def vllm_linear_prefix(block_idx: int, suffix: str) -> str:
    return f"model.layers.{block_idx}.{suffix}"
