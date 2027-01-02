# SPDX-License-Identifier: GPL-3.0-only
"""Clean-room Depth-5 MTP distillation for Qwen4-35B-A3B / Agent-Venus-35B / Agent-Venus-125B
on a single 96 GB GPU.

Produces a compact (~100–160 MiB) BF16 MTP overlay (`strix_qwen4_mtp_overlay_v1`)
holding the 26 non-expert, non-indexer MTP tensors (fc_embedding, fc_hidden,
pre_fc_norms, attn/mlp/final HyperConnection mixers, QSA full-attention
q/k/v/o + qk_norm, router gate, and shared_expert) so it loads identically
across all quantized & BF16 Qwen4 / Agent-Venus recipes without touching
checkpoint-specific expert quantization formats.

Matches `libstrix` serving arithmetic:
  - Simulates `dense_w8` group-128 symmetric int8 fake-quant on MTP dense
    linears during training (`--dense-w8-sim`, default on).
  - Pre-loads/dequantizes the frozen MTP routed experts to BF16 on GPU
    (~1.5 GiB for 35B / ~4.7 GiB for 125B) with fast `torch._grouped_mm`
    for fast 5-depth rollout epochs.
  - Captures exact 4-stream pre-final-mixer `multi_hidden` + top-64 target
    logits from either a local checkpoint directory OR an on-demand streamed
    Hugging Face Hub repository (`--max-cache-gb 40`), supporting both FP8
    and BF16 checkpoints, both FP8 and BF16 PLE n-gram tables, and both
    `Qwen4Moe` (40L H=2048 E=256) and `Qwen4Exp` (48L H=2560 E=512).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# Helpers & checkpoint index (local dir OR streaming HF Hub LRU cache)
# ---------------------------------------------------------------------------


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[qwen4-mtp {ts}] {msg}", flush=True)


class ShardedSafetensorsIndex:
    """Lazy tensor reader over HF sharded safetensors (`model.safetensors.index.json`).

    Accepts either a local model directory or a Hugging Face Hub repo ID
    (streaming shards on demand under an LRU local SSD cache budget).
    """

    def __init__(
        self,
        model_dir: str | Path,
        cache_dir: str | Path | None = None,
        max_cache_gb: float = 40.0,
    ) -> None:
        self.repo_or_dir = str(model_dir)
        p = Path(model_dir)
        self.local_root: Path | None = p if p.is_dir() else None
        self.max_cache_bytes = int(max_cache_gb * (1024**3))
        self._lock = threading.Lock()
        self._dl_locks: dict[str, threading.Lock] = {}
        self._handles: OrderedDict[str, object] = OrderedDict()
        self._downloaded: OrderedDict[str, int] = OrderedDict()

        if self.local_root is not None:
            self.model_dir = self.local_root
            self.cache_dir: Path | None = None
        else:
            from huggingface_hub import HfApi, hf_hub_download

            self.cache_dir = Path(cache_dir) if cache_dir is not None else Path("/tmp/qwen4_mtp_hf_cache")
            self.model_dir = self.cache_dir / "meta"
            self.model_dir.mkdir(parents=True, exist_ok=True)
            api = HfApi()
            files = api.list_repo_files(self.repo_or_dir)
            for fn in files:
                if fn.endswith(".safetensors") or "/" in fn:
                    continue
                dst = self.model_dir / fn
                if not dst.exists():
                    hf_hub_download(self.repo_or_dir, filename=fn, local_dir=str(self.model_dir))
            shards_dir = self.cache_dir / "shards"
            if shards_dir.is_dir():
                for existing in sorted(shards_dir.glob("*.safetensors"), key=lambda x: x.stat().st_mtime):
                    self._downloaded[existing.name] = existing.stat().st_size

        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(f"Missing {idx_path}")
        self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self.shard_to_keys: dict[str, list[str]] = {}
        for k, sf in self.weight_map.items():
            self.shard_to_keys.setdefault(sf, []).append(k)

    def _get_dl_lock(self, fname: str) -> threading.Lock:
        with self._lock:
            lk = self._dl_locks.get(fname)
            if lk is None:
                lk = threading.Lock()
                self._dl_locks[fname] = lk
            return lk

    def _ensure_shard(self, fname: str) -> Path:
        if self.local_root is not None:
            return self.local_root / fname
        assert self.cache_dir is not None
        p = self.cache_dir / "shards" / fname
        with self._lock:
            if p.exists():
                if fname in self._downloaded:
                    self._downloaded.move_to_end(fname, last=True)
                else:
                    self._downloaded[fname] = p.stat().st_size
                return p
        dl_lk = self._get_dl_lock(fname)
        with dl_lk:
            if p.exists():
                with self._lock:
                    self._downloaded[fname] = p.stat().st_size
                    self._downloaded.move_to_end(fname, last=True)
                return p
            p.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                while self._downloaded and sum(self._downloaded.values()) > self.max_cache_bytes:
                    old_fn, _ = self._downloaded.popitem(last=False)
                    self._handles.pop(old_fn, None)
                    old_p = self.cache_dir / "shards" / old_fn
                    if old_p.exists():
                        old_p.unlink()
            from huggingface_hub import hf_hub_download

            hf_hub_download(self.repo_or_dir, filename=fname, local_dir=str(self.cache_dir / "shards"))
            sz = p.stat().st_size if p.exists() else 0
            with self._lock:
                self._downloaded[fname] = sz
                self._downloaded.move_to_end(fname, last=True)
            return p

    def prefetch_shards(self, fnames: list[str]) -> None:
        if self.local_root is not None:
            return
        for fn in fnames:
            self._ensure_shard(fn)

    def evict_shard(self, fname: str) -> None:
        with self._lock:
            self._handles.pop(fname, None)
            if self.local_root is None and self.cache_dir is not None:
                self._downloaded.pop(fname, None)
                p = self.cache_dir / "shards" / fname
                if p.exists():
                    p.unlink()

    def _open(self, fname: str):
        with self._lock:
            h = self._handles.get(fname)
            if h is not None:
                self._handles.move_to_end(fname)
                return h
        p = self._ensure_shard(fname)
        h = safe_open(str(p), framework="pt", device="cpu")
        with self._lock:
            if len(self._handles) >= 12:
                self._handles.popitem(last=False)
            self._handles[fname] = h
        return h

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def shards_for_prefix(self, prefix: str, exclude_substr: str = "ngram_embedding") -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for k, sf in self.weight_map.items():
            if not k.startswith(prefix):
                continue
            if exclude_substr and exclude_substr in k:
                continue
            if sf not in seen:
                seen.add(sf)
                out.append(sf)
        return out

    def get(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        fname = self.weight_map[key]
        t = self._open(fname).get_tensor(key)
        return t.to(device) if str(device) != "cpu" else t

    def get_bf16(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        return self.get(key, device=device).to(torch.bfloat16)

    def close(self) -> None:
        with self._lock:
            self._handles.clear()


def dequant_fp8_block128(
    w_fp8: torch.Tensor, scale_inv: torch.Tensor, block: int = 128
) -> torch.Tensor:
    """Dequantize [..., N, K] FP8-E4M3 tensor with [..., ceil(N/128), ceil(K/128)] fp32 scales."""
    lead = w_fp8.shape[:-2]
    n, k = w_fp8.shape[-2], w_fp8.shape[-1]
    w_f = w_fp8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    s_exp = s.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    s_exp = s_exp[..., :n, :k]
    return (w_f * s_exp).to(torch.bfloat16)


def fake_quant_w8_g128(w: torch.Tensor) -> torch.Tensor:
    """STE group-128 symmetric int8 fake-quant matching `libstrix` dense_w8."""
    n, k = w.shape
    if k % 128 != 0:
        return w
    g = w.float().view(n, k // 128, 128)
    s = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(g / s), -127.0, 127.0) * s
    q_bf16 = q.view(n, k).to(w.dtype)
    return w + (q_bf16 - w).detach()


# ---------------------------------------------------------------------------
# Pure-PyTorch Qwen4-35B-A3B primitives (bit-exact with strix-vllm qwen4_exp)
# ---------------------------------------------------------------------------


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * (1.0 + w.float())).to(x.dtype)


def grouped_gemma_rms_norm(
    x: torch.Tensor, w: torch.Tensor, groups: int, eps: float = 1e-6
) -> torch.Tensor:
    orig = x.shape
    gdim = orig[-1] // groups
    xg = x.float().view(*orig[:-1], groups, gdim)
    rrms = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + eps)
    wg = w.float().view(groups, gdim)
    y = xg * rrms * (1.0 + wg)
    return y.view(orig).to(x.dtype)


def rms_norm_gated_sigmoid(
    x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Qwen4 GDN RMSNormGated: norm_before_gate=True, standard RMSNorm w, activation=sigmoid."""
    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = xf * rrms * w.float()
    y = y * torch.sigmoid(z.float())
    return y.to(x.dtype)


def hc_mix_fn(
    h: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inj: torch.Tensor | None,
    hc_count: int = 4,
    eps: float = 1e-6,
    dense_w8_sim: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """GatedResidual.mix: returns (block_input [..., H], injection [..., hc_count] or None)."""
    xn = grouped_gemma_rms_norm(h, hc_norm_w, groups=hc_count, eps=eps)
    wd = fake_quant_w8_g128(w_down) if dense_w8_sim else w_down
    wu = fake_quant_w8_g128(w_up) if dense_w8_sim else w_up
    low = F.linear(xn, wd)
    low = F.silu(low.float() / hc_count).to(xn.dtype)
    gate = F.linear(low, wu)
    block_in = (
        (torch.sigmoid(gate.float()) * xn.float())
        .view(*h.shape[:-1], hc_count, h.shape[-1] // hc_count)
        .mean(dim=-2)
        .to(h.dtype)
    )
    inj = F.linear(xn, w_inj) if w_inj is not None else None
    return block_in, inj


def hc_combine_fn(
    h: torch.Tensor,
    block_out: torch.Tensor,
    inj: torch.Tensor,
    hc_count: int = 4,
) -> torch.Tensor:
    """GatedResidual.combine: h_s <- h_s + block_out * (2 * sigmoid(inj_s / hc_count))."""
    hs = h.shape[-1] // hc_count
    scale = 2.0 * torch.sigmoid(inj.float() / hc_count)  # [..., hc_count]
    hv = h.float().view(*h.shape[:-1], hc_count, hs)
    out = hv + block_out.float().unsqueeze(-2) * scale.unsqueeze(-1)
    return out.view(h.shape).to(h.dtype)


def apply_partial_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int = 64,
    theta: float = 10_000_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partial NeoX RoPE on first `rotary_dim` dims. q,k: [B, T, H, D], positions: [T] or [B, T]."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, device=q.device, dtype=torch.float32) / rotary_dim)
    )
    pos_f = positions.to(device=q.device, dtype=torch.float32)
    if pos_f.ndim == 1:
        freqs = torch.einsum("t,d->td", pos_f, inv_freq)[None, :, None, :]  # [1, T, 1, half]
    else:
        freqs = torch.einsum("bt,d->btd", pos_f, inv_freq)[:, :, None, :]  # [B, T, 1, half]
    cos = freqs.cos()
    sin = freqs.sin()

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xr = x[..., :rotary_dim].float()
        x1, x2 = xr[..., :half], xr[..., half:]
        out_r = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
        return torch.cat([out_r, x[..., rotary_dim:]], dim=-1)

    return _rot(q), _rot(k)


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Chunked WY-form Gated DeltaRule (matching FLA chunk_gated_delta_rule).

    Inputs:
      q, k: [B, T, H, K] (L2-normalized, K=128)
      v:    [B, T, H, V] (V=128)
      g:    [B, T, H] (log-space decay <= 0)
      beta: [B, T, H] (in (0, 1))
    Returns:
      o:    [B, T, H, V]
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5

    pad = (-T) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    Tp = q.shape[1]
    NC = Tp // chunk_size
    C = chunk_size

    # [B, H, NC, C, ...]
    q_c = q.float().transpose(1, 2).view(B, H, NC, C, K) * scale
    k_c = k.float().transpose(1, 2).view(B, H, NC, C, K)
    v_c = v.float().transpose(1, 2).view(B, H, NC, C, V)
    g_c = g.float().transpose(1, 2).view(B, H, NC, C)
    beta_c = beta.float().transpose(1, 2).view(B, H, NC, C)

    g_cum = g_c.cumsum(dim=-1)  # [B, H, NC, C]
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    # Decay matrix inside chunk: exp(g_cum[i] - g_cum[j]) for i >= j
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, NC, C, C]
    decay_strict = torch.where(tril_strict, g_diff.clamp(-40.0, 40.0).exp(), torch.zeros_like(g_diff))
    decay_inc = torch.where(tril_inc, g_diff.clamp(-40.0, 40.0).exp(), torch.zeros_like(g_diff))

    # Solve (I + strict_tril(beta * decay * (K K^T)))^{-1}
    kkt = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, H, NC, C, C]
    A = beta_c.unsqueeze(-1) * decay_strict * kkt
    # Lower-triangular inversion via Neumann / exact solve: solve (I + A) X = I
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    M_inv = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False, unitriangular=True)

    # WY factors: W = M_inv @ (beta * exp(g_cum) * K), U = M_inv @ (beta * V)
    k_scaled = k_c * (beta_c * g_cum.clamp(-40.0, 40.0).exp()).unsqueeze(-1)
    v_scaled = v_c * beta_c.unsqueeze(-1)
    W = torch.matmul(M_inv, k_scaled)  # [B, H, NC, C, K]
    U = torch.matmul(M_inv, v_scaled)  # [B, H, NC, C, V]

    qkt = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_inc  # [B, H, NC, C, C]

    S = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
    outs = []
    for c in range(NC):
        wc = W[:, :, c]  # [B, H, C, K]
        uc = U[:, :, c]  # [B, H, C, V]
        qc = q_c[:, :, c]  # [B, H, C, K]
        kc = k_c[:, :, c]  # [B, H, C, K]
        gc = g_cum[:, :, c]  # [B, H, C]
        g_end = gc[:, :, -1:]  # [B, H, 1]

        v_new = uc - torch.matmul(wc, S)  # [B, H, C, V]
        o_inter = torch.matmul(qc * gc.clamp(-40.0, 40.0).exp().unsqueeze(-1), S)
        o_intra = torch.matmul(qkt[:, :, c], v_new)
        outs.append(o_inter + o_intra)

        k_decay = kc * (g_end - gc).clamp(-40.0, 40.0).exp().unsqueeze(-1)
        S = S * g_end.clamp(-40.0, 40.0).exp().unsqueeze(-1) + torch.matmul(
            k_decay.transpose(-1, -2), v_new
        )

    out = torch.cat(outs, dim=2).transpose(1, 2)[:, :T]  # [B, T, H, V]
    return out.to(v.dtype)


_GROUPED_MM_OK: bool | None = None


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
            x_ref = x.detach().clone().requires_grad_(True)
            chunks = [
                F.linear(x_ref[a:b], w[e])
                for e, (a, b) in enumerate([(0, 5), (5, 5), (5, 11), (11, 16)])
                if b > a
            ]
            y_ref = torch.cat(chunks, dim=0)
            y_ref.sum().backward()
            ok = (
                (y.detach() - y_ref.detach()).abs().max().item() < 5e-2
                and (x.grad - x_ref.grad).abs().max().item() < 5e-2
            )
        _GROUPED_MM_OK = bool(ok)
        _log(f"torch._grouped_mm self-test {'PASSED (fast path enabled)' if ok else 'FAILED'}")
    except Exception as exc:
        _log(f"torch._grouped_mm unavailable ({exc!r}), using per-expert loop fallback")
        _GROUPED_MM_OK = False
    return _GROUPED_MM_OK


def run_moe_bf16(
    x: torch.Tensor,
    w_router: torch.Tensor,
    w_gate_up_exp: torch.Tensor,
    w_down_exp: torch.Tensor,
    w_shared_gate: torch.Tensor,
    w_shared_up: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_shared_gating: torch.Tensor,
    top_k: int = 8,
    dense_w8_sim: bool = False,
) -> torch.Tensor:
    """Run Qwen4 256/512-expert top-k MoE + gated shared expert.

    w_gate_up_exp: [E, 2*I, H] (bf16), w_down_exp: [E, H, I] (bf16).
    """
    orig_shape = x.shape
    H = orig_shape[-1]
    xf = x.reshape(-1, H)
    M = xf.shape[0]
    E = w_gate_up_exp.shape[0]

    # Router: softmax over all experts -> top-k -> renormalize
    wr = fake_quant_w8_g128(w_router) if dense_w8_sim else w_router
    logits = F.linear(xf, wr).float()
    probs = F.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Sort tokens by expert for grouped GEMM
    flat_idx = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1).to(xf.dtype)
    tok_ids = torch.arange(M, device=x.device).repeat_interleave(top_k)
    order = torch.argsort(flat_idx)
    sorted_exp = flat_idx[order]
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]

    counts_t = torch.bincount(sorted_exp, minlength=E)
    if _check_grouped_mm(xf.device):
        offs = counts_t.cumsum(0, dtype=torch.int32)
        x_sorted = xf[sorted_tok]
        gu = _GroupedMMFrozenW.apply(x_sorted, w_gate_up_exp, offs)
        g_part, u_part = gu.chunk(2, dim=-1)
        act = F.silu(g_part) * u_part
        y_sorted = _GroupedMMFrozenW.apply(act, w_down_exp, offs)
        out = torch.zeros_like(xf)
        out.index_add_(0, sorted_tok, (y_sorted * sorted_w.unsqueeze(-1)).to(xf.dtype))
    else:
        counts = counts_t.tolist()
        out = torch.zeros_like(xf)
        pos = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            t_sel = sorted_tok[pos : pos + cnt]
            w_sel = sorted_w[pos : pos + cnt]
            xe = xf[t_sel]
            gu = F.linear(xe, w_gate_up_exp[e])
            g_part, u_part = gu.chunk(2, dim=-1)
            act = F.silu(g_part) * u_part
            ye = F.linear(act, w_down_exp[e])
            out.index_add_(0, t_sel, ye * w_sel.unsqueeze(-1))
            pos += cnt

    # Shared expert with sigmoid gating
    wsg = fake_quant_w8_g128(w_shared_gate) if dense_w8_sim else w_shared_gate
    wsu = fake_quant_w8_g128(w_shared_up) if dense_w8_sim else w_shared_up
    wsd = fake_quant_w8_g128(w_shared_down) if dense_w8_sim else w_shared_down
    sh_act = F.silu(F.linear(xf, wsg)) * F.linear(xf, wsu)
    sh_out = F.linear(sh_act, wsd)
    sh_gate = torch.sigmoid(F.linear(xf, w_shared_gating).float()).to(xf.dtype)
    out = out + sh_out * sh_gate
    return out.view(orig_shape)


# ---------------------------------------------------------------------------
# PLE (Layer 1 n-gram embedding + dilated conv1d)
# ---------------------------------------------------------------------------


def compute_ple_ngram_ids_cpu(
    input_ids: torch.Tensor,
    layer_multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    """Exact CPU vectorized port of `_ple_ngram_ids_kernel` for standalone sequences.

    input_ids: [N, T] int64 -> returns [N, T, 16] int64.
    """
    N, T = input_ids.shape
    ngram_size = int(layer_multipliers.numel())  # 3
    ctx_len = ngram_size - 1  # 2
    n_heads = ctx_len * heads_per_ngram  # 16
    mult = layer_multipliers.to(torch.int64)
    sizes = vocab_sizes.to(torch.int64).view(1, 1, n_heads)
    offsets = head_offsets.to(torch.int64).view(1, 1, n_heads)
    order = (torch.arange(n_heads, dtype=torch.int64) // heads_per_ngram + 2).view(1, 1, n_heads)

    ids = input_ids.to(torch.int64)
    mixed = (ids * mult[0]).unsqueeze(-1).expand(N, T, n_heads).clone()
    crossed = torch.zeros((N, T), dtype=torch.bool)

    for shift in range(1, ctx_len + 1):
        cand = torch.full((N, T), eos_token_id, dtype=torch.int64)
        cand[:, shift:] = ids[:, :-shift]
        cand = torch.where(crossed, torch.full_like(cand, eos_token_id), cand)
        crossed = crossed | (cand == eos_token_id)
        term = (cand * mult[shift]).unsqueeze(-1)
        mixed = torch.bitwise_xor(mixed, torch.where(order > shift, term, torch.zeros_like(term)))

    rem = torch.remainder(mixed, sizes)
    return rem + offsets


def lookup_ple_embeddings(
    idx: ShardedSafetensorsIndex,
    prefix: str,
    ngram_ids: torch.Tensor,
    split_ngram_parts: int = 128,
    prefetch_workers: int = 4,
) -> torch.Tensor:
    """Stream over the 128 FP8 or BF16 PLE shards on CPU and gather exact BF16 rows.

    Groups parts by safetensors file, prefetches upcoming shards in parallel
    when streaming from HF Hub, and immediately evicts PLE-only shards.
    Returns: [N, T, H_ple] bf16 on CPU.
    """
    N, T, H_ng = ngram_ids.shape
    flat_ids = ngram_ids.reshape(-1)
    scale_key = f"{prefix}.ple_embedding.ngram_embedding.weight_scale"
    scale = idx.get(scale_key).float().item() if idx.has(scale_key) else 1.0

    # Group PLE shard indices by safetensors file so each file is downloaded & read once
    file_to_parts: dict[str, list[int]] = {}
    for s in range(split_ngram_parts):
        k = f"{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight"
        file_to_parts.setdefault(idx.weight_map[k], []).append(s)

    ordered_files = sorted(file_to_parts.keys())
    s0 = idx.get(f"{prefix}.ple_embedding.ngram_embedding.shard_0.weight")
    shard_rows, head_dim = int(s0.shape[0]), int(s0.shape[1])
    del s0
    out = torch.empty((flat_ids.numel(), head_dim), dtype=torch.bfloat16)

    def _process_file(sf_name: str, parts: list[int]) -> None:
        for s in parts:
            lo = s * shard_rows
            hi = lo + shard_rows
            mask = (flat_ids >= lo) & (flat_ids < hi)
            if not mask.any():
                continue
            w = idx.get(f"{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight")
            local_idx = flat_ids[mask] - lo
            if scale != 1.0 or w.dtype != torch.bfloat16:
                gathered = (w[local_idx].to(torch.float32) * scale).to(torch.bfloat16)
            else:
                gathered = w[local_idx]
            out[mask] = gathered
            del w
        non_ple = [k for k in idx.shard_to_keys.get(sf_name, []) if "ngram_embedding" not in k]
        if not non_ple:
            idx.evict_shard(sf_name)

    if idx.local_root is None and prefetch_workers > 1:
        # Pipeline downloads up to `prefetch_workers` files ahead of CPU gather
        with ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
            inflight: OrderedDict[str, Future] = OrderedDict()
            next_i = 0
            while next_i < min(prefetch_workers, len(ordered_files)):
                fn = ordered_files[next_i]
                inflight[fn] = pool.submit(idx._ensure_shard, fn)
                next_i += 1
            for done_cnt, sf_name in enumerate(ordered_files, start=1):
                fut = inflight.pop(sf_name)
                fut.result()
                if next_i < len(ordered_files):
                    fn = ordered_files[next_i]
                    inflight[fn] = pool.submit(idx._ensure_shard, fn)
                    next_i += 1
                _process_file(sf_name, file_to_parts[sf_name])
                if done_cnt % 32 == 0 or done_cnt == len(ordered_files):
                    _log(f"  PLE shard files processed: {done_cnt}/{len(ordered_files)}")
    else:
        for sf_name in ordered_files:
            _process_file(sf_name, file_to_parts[sf_name])

    return out.view(N, T, H_ng * head_dim)


# Backward-compatible alias
lookup_ple_embeddings_fp8 = lookup_ple_embeddings


def apply_ple_layer(
    h: torch.Tensor,
    ple_emb: torch.Tensor,
    idx: ShardedSafetensorsIndex,
    prefix: str,
    eps: float = 1e-6,
    hc_count: int = 4,
    dilation: int = 3,
) -> torch.Tensor:
    """Exact Qwen4ExpPLELayer forward on [B, T, 8192] bf16."""
    dev = h.device
    B, T, HC_H = h.shape
    H = HC_H // hc_count
    w_key = idx.get_bf16(f"{prefix}.key_proj.weight", dev)
    w_val = idx.get_bf16(f"{prefix}.value_proj.weight", dev)
    nk = idx.get_bf16(f"{prefix}.norm_key.weight", dev)
    nq = idx.get_bf16(f"{prefix}.norm_query.weight", dev)
    nc = idx.get_bf16(f"{prefix}.norm_conv.weight", dev)
    w_conv = idx.get_bf16(f"{prefix}.conv1d.weight", dev)  # [8192, 1, 4]

    key = F.linear(ple_emb, w_key)  # [B, T, 8192]
    val = F.linear(ple_emb, w_val)  # [B, T, 2048]

    k_n = grouped_gemma_rms_norm(key, nk, groups=hc_count, eps=eps).view(B, T, hc_count, H)
    q_n = grouped_gemma_rms_norm(h, nq, groups=hc_count, eps=eps).view(B, T, hc_count, H)
    dot = (k_n.float() * q_n.float()).sum(dim=-1) / math.sqrt(H)  # [B, T, hc_count]
    sign = torch.sign(dot)
    mag = torch.sqrt(dot.abs().clamp_min(1e-6))
    g = torch.sigmoid(sign * mag).to(h.dtype)  # [B, T, hc_count]

    gated = (g.unsqueeze(-1) * val.unsqueeze(-2)).view(B, T, HC_H)
    conv_in = grouped_gemma_rms_norm(gated, nc, groups=hc_count, eps=eps)

    K = w_conv.shape[-1]
    pad = (K - 1) * dilation
    x_c = F.pad(conv_in.transpose(1, 2), (pad, 0))
    conv_out = F.conv1d(x_c, w_conv, groups=HC_H, dilation=dilation).transpose(1, 2)
    conv_out = F.silu(conv_out.float()).to(h.dtype)
    return h + gated + conv_out


# ---------------------------------------------------------------------------
# Corpus builder (code + tools + math + prose + FR/DE)
# ---------------------------------------------------------------------------


def build_diverse_corpus(tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    def _pack(texts: Iterator[str], target_seqs: int, tag: str) -> list[list[int]]:
        seqs: list[list[int]] = []
        buf: list[int] = []
        eos = tokenizer.eos_token_id or 248044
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
                if len(seqs) >= target_seqs:
                    _log(f"corpus[{tag}]: {len(seqs)}/{target_seqs} seqs")
                    return seqs
        _log(f"corpus[{tag}]: {len(seqs)}/{target_seqs} seqs")
        return seqs

    n_code = int(n_seqs * 0.35)
    n_tools = int(n_seqs * 0.10)
    n_math = int(n_seqs * 0.20)
    n_wiki = int(n_seqs * 0.20)
    n_fr = (n_seqs - n_code - n_tools - n_math - n_wiki) // 2
    n_de = n_seqs - n_code - n_tools - n_math - n_wiki - n_fr

    all_seqs: list[list[int]] = []

    ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    all_seqs.extend(
        _pack(
            (f"### Instruction:\n{r.get('instruction','')}\n### Code:\n{r.get('output','')}" for r in ds_code),
            n_code,
            "code-python",
        )
    )

    ds_tools = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
    all_seqs.extend(
        _pack(
            (f"{r.get('system','')}\n{r.get('chat','')}" for r in ds_tools),
            n_tools,
            "tool-calling",
        )
    )

    ds_math = load_dataset("openai/gsm8k", "main", split="train")
    all_seqs.extend(
        _pack((f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_math), n_math, "gsm8k")
    )

    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    all_seqs.extend(_pack((r["text"] for r in ds_wiki), n_wiki, "wikitext-103"))

    for lang, n_l in [("20231101.fr", n_fr), ("20231101.de", n_de)]:
        ds_l = load_dataset("wikimedia/wikipedia", lang, split="train", streaming=True)
        all_seqs.extend(_pack((r["text"] for r in ds_l), n_l, f"wiki-{lang[-2:]}"))

    # Interleave deterministically across domains so train/val splits are balanced
    perm = torch.randperm(len(all_seqs), generator=torch.Generator().manual_seed(42)).tolist()
    all_seqs = [all_seqs[i] for i in perm[:n_seqs]]
    return torch.tensor(all_seqs, dtype=torch.int32)


# ---------------------------------------------------------------------------
# Stage 1: Layer-by-layer rollout capture from Qwen4-35B-A3B-FP8
# ---------------------------------------------------------------------------


def _load_layer_experts_bf16(
    idx: ShardedSafetensorsIndex, prefix: str, n_experts: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load & dequantize 256 FP8 block-128 experts into stacked [E, 2*I, H] and [E, H, I] BF16."""
    # Check if checkpoint stores stacked BF16 or per-expert FP8
    if idx.has(f"{prefix}.experts.gate_up_proj"):
        gu = idx.get_bf16(f"{prefix}.experts.gate_up_proj", device)
        dn = idx.get_bf16(f"{prefix}.experts.down_proj", device)
        return gu, dn

    gu_list = []
    dn_list = []
    for e in range(n_experts):
        ep = f"{prefix}.experts.{e}"
        wg = dequant_fp8_block128(
            idx.get(f"{ep}.gate_proj.weight", device),
            idx.get(f"{ep}.gate_proj.weight_scale_inv", device),
        )
        wu = dequant_fp8_block128(
            idx.get(f"{ep}.up_proj.weight", device),
            idx.get(f"{ep}.up_proj.weight_scale_inv", device),
        )
        wd = dequant_fp8_block128(
            idx.get(f"{ep}.down_proj.weight", device),
            idx.get(f"{ep}.down_proj.weight_scale_inv", device),
        )
        gu_list.append(torch.cat([wg, wu], dim=0))
        dn_list.append(wd)
    return torch.stack(gu_list, dim=0), torch.stack(dn_list, dim=0)


@torch.no_grad()
def capture_target_rollouts(
    idx: ShardedSafetensorsIndex,
    work_dir: Path,
    n_seqs: int,
    seq_len: int,
    capture_batch: int,
    topk: int = 64,
) -> Path:
    out_pt = work_dir / "target_rollouts.pt"
    cfg = json.loads((idx.model_dir / "config.json").read_text())["text_config"]
    hc_count = int(cfg["hc_count"])
    H = int(cfg["hidden_size"])

    if out_pt.exists():
        _log(f"reusing cached rollout dataset {out_pt}")
        return out_pt

    from transformers import AutoTokenizer

    n_layers = int(cfg["num_hidden_layers"])
    layer_types: list[str] = cfg["layer_types"]
    eps = float(cfg["rms_norm_eps"])
    n_experts = int(cfg["num_experts"])
    top_k_exp = int(cfg["num_experts_per_tok"])
    eos_id = int(cfg["eos_token_id"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    rotary_dim = int(head_dim * float(cfg["partial_rotary_factor"]))
    rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    num_k_heads = int(cfg["linear_num_key_heads"])
    num_v_heads = int(cfg["linear_num_value_heads"])
    head_k_dim = int(cfg["linear_key_head_dim"])
    head_v_dim = int(cfg["linear_value_head_dim"])
    ple_layer_ids = set(cfg["ple_layer_ids"])

    tokenizer = AutoTokenizer.from_pretrained(str(idx.model_dir), trust_remote_code=True)
    seqs = build_diverse_corpus(tokenizer, n_seqs, seq_len)  # [N, seq_len+1]
    inp_ids = seqs[:, :seq_len]  # [N, T]
    N, T = inp_ids.shape

    dev = torch.device("cuda")

    # Pre-compute PLE embeddings on CPU once (streams 128 FP8/BF16 shards, evicting PLE-only files)
    ple_embs_cpu: dict[int, torch.Tensor] = {}
    for l in range(n_layers):
        if (l + 1) in ple_layer_ids:
            t0 = time.time()
            pp = f"model.language_model.layers.{l}.ple"
            mult = idx.get(f"{pp}.ple_embedding.layer_multipliers")
            vsizes = idx.get(f"{pp}.ple_embedding.ngram_heads_vocab_sizes")
            offs = idx.get(f"{pp}.ple_embedding.ngram_heads_offsets")
            ng_ids = compute_ple_ngram_ids_cpu(inp_ids, mult, vsizes, offs, eos_id)
            ple_embs_cpu[l] = lookup_ple_embeddings(
                idx, pp, ng_ids, split_ngram_parts=int(cfg["split_ngram_parts"])
            )
            _log(f"layer {l} PLE lookup complete in {time.time() - t0:.1f}s ({ple_embs_cpu[l].shape})")

    # Compute shard lifetime across layers so streamed shards can be prefetched & evicted cleanly
    keep_shards: set[str] = set()
    for k, sf in idx.weight_map.items():
        if (
            k.startswith("mtp.")
            or k == "lm_head.weight"
            or k == "model.language_model.embed_tokens.weight"
            or k.startswith("model.language_model.hyper_connection_mixer.")
        ):
            keep_shards.add(sf)
    layer_shards: list[list[str]] = [
        idx.shards_for_prefix(f"model.language_model.layers.{l}.") for l in range(n_layers)
    ]
    last_use_layer: dict[str, int] = {}
    for l, sfs in enumerate(layer_shards):
        for sf in sfs:
            last_use_layer[sf] = l

    # Initial embedding -> [N, T, hc_count*H] on CPU
    embed_w = idx.get_bf16("model.language_model.embed_tokens.weight", dev)
    hidden_cpu = torch.empty((N, T, hc_count * H), dtype=torch.bfloat16)
    for b0 in range(0, N, capture_batch):
        b1 = min(N, b0 + capture_batch)
        e = F.embedding(inp_ids[b0:b1].to(dev), embed_w)  # [B, T, H]
        hidden_cpu[b0:b1] = e.repeat(1, 1, hc_count).cpu()
    del embed_w
    torch.cuda.empty_cache()

    positions = torch.arange(T, device=dev, dtype=torch.long)
    t_start = time.time()

    prefetch_pool = ThreadPoolExecutor(max_workers=2) if idx.local_root is None else None
    prefetch_fut: Future | None = None
    if prefetch_pool is not None and n_layers > 0:
        prefetch_fut = prefetch_pool.submit(idx.prefetch_shards, layer_shards[0])

    try:
        for l in range(n_layers):
            if prefetch_fut is not None:
                prefetch_fut.result()
                prefetch_fut = None
            if prefetch_pool is not None and l + 1 < n_layers:
                prefetch_fut = prefetch_pool.submit(idx.prefetch_shards, layer_shards[l + 1])

            lp = f"model.language_model.layers.{l}"
            ltype = layer_types[l]

            # Load HC weights
            ah_norm = idx.get_bf16(f"{lp}.attn_hyper_connection.hc_norm.weight", dev)
            ah_down = idx.get_bf16(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight", dev)
            ah_up = idx.get_bf16(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight", dev)
            ah_inj = idx.get_bf16(f"{lp}.attn_hyper_connection.block_inject_weight.weight", dev)

            mh_norm = idx.get_bf16(f"{lp}.mlp_hyper_connection.hc_norm.weight", dev)
            mh_down = idx.get_bf16(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight", dev)
            mh_up = idx.get_bf16(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight", dev)
            mh_inj = idx.get_bf16(f"{lp}.mlp_hyper_connection.block_inject_weight.weight", dev)

            # Load attention weights
            if ltype == "linear_attention":
                ap = f"{lp}.linear_attn"
                w_qkv = idx.get_bf16(f"{ap}.in_proj_qkv.weight", dev)
                w_z = idx.get_bf16(f"{ap}.in_proj_z.weight", dev)
                w_a = idx.get_bf16(f"{ap}.in_proj_a.weight", dev)
                w_b = idx.get_bf16(f"{ap}.in_proj_b.weight", dev)
                w_conv = idx.get_bf16(f"{ap}.conv1d.weight", dev)
                a_log = idx.get(f"{ap}.A_log", dev).float()
                dt_bias = idx.get(f"{ap}.dt_bias", dev).float()
                w_norm = idx.get_bf16(f"{ap}.norm.weight", dev)
                w_out = idx.get_bf16(f"{ap}.out_proj.weight", dev)
            else:
                ap = f"{lp}.self_attn"
                w_q = idx.get_bf16(f"{ap}.q_proj.weight", dev)
                w_k = idx.get_bf16(f"{ap}.k_proj.weight", dev)
                w_v = idx.get_bf16(f"{ap}.v_proj.weight", dev)
                w_o = idx.get_bf16(f"{ap}.o_proj.weight", dev)
                w_qn = idx.get_bf16(f"{ap}.q_norm.weight", dev)
                w_kn = idx.get_bf16(f"{ap}.k_norm.weight", dev)

            # Load MoE weights (dequant FP8 block-128 or load BF16 experts once per layer)
            mp = f"{lp}.mlp"
            w_router = idx.get_bf16(f"{mp}.gate.weight", dev)
            w_gu_exp, w_dn_exp = _load_layer_experts_bf16(idx, mp, n_experts, dev)
            w_sg = idx.get_bf16(f"{mp}.shared_expert.gate_proj.weight", dev)
            w_su = idx.get_bf16(f"{mp}.shared_expert.up_proj.weight", dev)
            w_sd = idx.get_bf16(f"{mp}.shared_expert.down_proj.weight", dev)
            w_sgate = idx.get_bf16(f"{mp}.shared_expert_gate.weight", dev)

            for b0 in range(0, N, capture_batch):
                b1 = min(N, b0 + capture_batch)
                h = hidden_cpu[b0:b1].to(dev)
                B = h.shape[0]

                if l in ple_embs_cpu:
                    h = apply_ple_layer(
                        h, ple_embs_cpu[l][b0:b1].to(dev), idx, f"{lp}.ple", eps=eps, hc_count=hc_count
                    )

                x_attn, inj_attn = hc_mix_fn(h, ah_norm, ah_down, ah_up, ah_inj, hc_count=hc_count, eps=eps)
                if ltype == "linear_attention":
                    qkv = F.linear(x_attn, w_qkv)
                    z = F.linear(x_attn, w_z).view(B, T, num_v_heads, head_v_dim)
                    a = F.linear(x_attn, w_a).float()
                    b = F.linear(x_attn, w_b).float()
                    k_sz = w_conv.shape[-1]
                    qkv_c = F.conv1d(
                        F.pad(qkv.transpose(1, 2), (k_sz - 1, 0)),
                        w_conv,
                        groups=qkv.shape[-1],
                    ).transpose(1, 2)
                    qkv_c = F.silu(qkv_c)
                    kd = num_k_heads * head_k_dim
                    vd = num_v_heads * head_v_dim
                    q, k, v = qkv_c.split([kd, kd, vd], dim=-1)
                    q = q.view(B, T, num_k_heads, head_k_dim)
                    k = k.view(B, T, num_k_heads, head_k_dim)
                    v = v.view(B, T, num_v_heads, head_v_dim)
                    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x_attn.dtype)
                    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x_attn.dtype)
                    rep = num_v_heads // num_k_heads
                    if rep > 1:
                        q = q.repeat_interleave(rep, dim=2)
                        k = k.repeat_interleave(rep, dim=2)
                    g = -a_log.exp() * F.softplus(a + dt_bias)
                    beta = torch.sigmoid(b)
                    y = chunk_gated_delta_rule(q, k, v, g, beta)
                    y = rms_norm_gated_sigmoid(y, z, w_norm, eps=eps).reshape(B, T, vd)
                    attn_out = F.linear(y, w_out)
                else:
                    q_gate = F.linear(x_attn, w_q).view(B, T, n_heads, 2 * head_dim)
                    q, gate = q_gate.chunk(2, dim=-1)
                    k = F.linear(x_attn, w_k).view(B, T, n_kv_heads, head_dim)
                    v = F.linear(x_attn, w_v).view(B, T, n_kv_heads, head_dim)
                    q = gemma_rms_norm(q, w_qn, eps=eps)
                    k = gemma_rms_norm(k, w_kn, eps=eps)
                    q, k = apply_partial_neox_rope(q, k, positions, rotary_dim=rotary_dim, theta=rope_theta)
                    y = F.scaled_dot_product_attention(
                        q.transpose(1, 2),
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        is_causal=True,
                        enable_gqa=True,
                    ).transpose(1, 2)
                    y = (y * torch.sigmoid(gate.float()).to(y.dtype)).reshape(B, T, n_heads * head_dim)
                    attn_out = F.linear(y, w_o)

                h = hc_combine_fn(h, attn_out, inj_attn, hc_count=hc_count)
                x_mlp, inj_mlp = hc_mix_fn(h, mh_norm, mh_down, mh_up, mh_inj, hc_count=hc_count, eps=eps)
                mlp_out = run_moe_bf16(
                    x_mlp, w_router, w_gu_exp, w_dn_exp, w_sg, w_su, w_sd, w_sgate, top_k=top_k_exp
                )
                h = hc_combine_fn(h, mlp_out, inj_mlp, hc_count=hc_count)
                hidden_cpu[b0:b1] = h.cpu()

            if l in ple_embs_cpu:
                del ple_embs_cpu[l]
            del w_gu_exp, w_dn_exp
            # Evict shards whose last needed layer is l (unless needed later by lm_head / MTP)
            if idx.local_root is None:
                for sf in layer_shards[l]:
                    if sf not in keep_shards and last_use_layer.get(sf, n_layers) <= l:
                        idx.evict_shard(sf)
            torch.cuda.empty_cache()
            if (l + 1) % 5 == 0 or l == n_layers - 1:
                _log(f"rollout target layer {l + 1}/{n_layers} ({time.time() - t_start:.0f}s)")
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True)

    # Final HC mixer -> sample_hidden -> lm_head -> top-64 target logits + PPL sanity check
    fm_norm = idx.get_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", dev)
    fm_down = idx.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev)
    fm_up = idx.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev)
    lm_head_w = idx.get_bf16("lm_head.weight", dev)

    top_ids = torch.empty((N, T, topk), dtype=torch.int32)
    top_logprobs = torch.empty((N, T, topk), dtype=torch.float16)

    for b0 in range(0, N, max(1, capture_batch // 4)):
        b1 = min(N, b0 + max(1, capture_batch // 4))
        h = hidden_cpu[b0:b1].to(dev)
        sample_h, _ = hc_mix_fn(h, fm_norm, fm_down, fm_up, None, hc_count=hc_count, eps=eps)
        logits = F.linear(sample_h, lm_head_w)  # [B, T, V]
        logp = F.log_softmax(logits.float(), dim=-1)
        if b0 == 0:
            tgt = seqs[0, 1 : T + 1].to(dev, dtype=torch.long)
            ce = F.nll_loss(logp[0], tgt).item()
            _log(f"teacher forward sanity check: seq0 CE={ce:.4f}, PPL={math.exp(ce):.2f}")
            if ce > 4.0:
                raise RuntimeError(f"Sanity check FAILED: seq0 CE={ce:.4f} (PPL={math.exp(ce):.2f})")
        vals, inds = torch.topk(logp, topk, dim=-1)
        top_ids[b0:b1] = inds.to(torch.int32).cpu()
        top_logprobs[b0:b1] = vals.to(torch.float16).cpu()

    del fm_norm, fm_down, fm_up, lm_head_w
    torch.cuda.empty_cache()

    work_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seqs": seqs,  # [N, T+1] int32
            "multi_hidden": hidden_cpu,  # [N, T, hc_count*H] bf16
            "top_ids": top_ids,  # [N, T, 64] int32
            "top_logprobs": top_logprobs,  # [N, T, 64] fp16
        },
        out_pt,
    )
    gb = out_pt.stat().st_size / (1024**3)
    _log(f"saved rollout dataset to {out_pt} ({gb:.2f} GiB)")
    return out_pt


# ---------------------------------------------------------------------------
# Stage 2: Trainable Qwen4 Depth-5 MTP module (29 dense tensors trainable,
#          256 routed experts frozen BF16 on GPU)
# ---------------------------------------------------------------------------


DENSE_MTP_KEYS = [
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
]


class TrainableQwen4MTP(nn.Module):
    """Exact PyTorch replica of `Qwen4ExpMTP` with trainable dense params & frozen BF16 experts."""

    def __init__(
        self,
        idx: ShardedSafetensorsIndex,
        cfg: dict,
        device: torch.device,
        dense_w8_sim: bool = True,
    ) -> None:
        super().__init__()
        self.H = int(cfg["hidden_size"])
        self.hc_count = int(cfg["hc_count"])
        self.eps = float(cfg["rms_norm_eps"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rotary_dim = int(self.head_dim * float(cfg["partial_rotary_factor"]))
        self.rope_theta = float(cfg["rope_parameters"]["rope_theta"])
        self.top_k = int(cfg["num_experts_per_tok"])
        self.dense_w8_sim = dense_w8_sim

        self.params = nn.ParameterDict()
        for k in DENSE_MTP_KEYS:
            w = idx.get_bf16(k, device)
            # Store in fp32 for stable AdamW updates, cast to bf16 in forward
            self.params[k.replace(".", "__")] = nn.Parameter(w.float())

        # Frozen pre-loaded/dequantized BF16 experts on GPU (~1.5 GiB 35B / ~4.7 GiB 125B)
        gu_exp, dn_exp = _load_layer_experts_bf16(
            idx, "mtp.layers.0.mlp", int(cfg["num_experts"]), device
        )
        self.register_buffer("w_gu_exp", gu_exp, persistent=False)
        self.register_buffer("w_dn_exp", dn_exp, persistent=False)
        self.register_buffer(
            "embed_w", idx.get_bf16("model.language_model.embed_tokens.weight", device), persistent=False
        )
        self.register_buffer("lm_head_w", idx.get_bf16("lm_head.weight", device), persistent=False)

    def _p(self, key: str) -> torch.Tensor:
        return self.params[key.replace(".", "__")].to(torch.bfloat16)

    def _lin(self, x: torch.Tensor, key: str) -> torch.Tensor:
        w = self._p(key)
        if self.dense_w8_sim and self.training:
            w = fake_quant_w8_g128(w)
        return F.linear(x, w)

    def forward_step(
        self,
        token_ids: torch.Tensor,
        multi_hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single MTP step.

        token_ids:    [B, T] int64
        multi_hidden: [B, T, 8192] bf16
        positions:    [T] int64
        Returns: (sample_hidden [B, T, 2048], next_multi_hidden [B, T, 8192])
        """
        B, T = token_ids.shape
        sim = self.dense_w8_sim and self.training

        emb = F.embedding(token_ids, self.embed_w)
        emb = gemma_rms_norm(emb, self._p("mtp.pre_fc_norm_embedding.weight"), eps=self.eps)
        emb = self._lin(emb, "mtp.fc_embedding.weight")  # [B, T, H]

        # Note: pre_fc_norm_hidden is a SINGLE GemmaRMSNorm over all hc_count*H dims!
        h = gemma_rms_norm(multi_hidden, self._p("mtp.pre_fc_norm_hidden.weight"), eps=self.eps)
        h = h.view(B, T, self.hc_count, self.H)
        h = self._lin(h, "mtp.fc_hidden.weight")
        h = (h + emb.unsqueeze(-2)).reshape(B, T, self.hc_count * self.H)

        # Layer 0 attention HC + full causal GQA
        x_attn, inj_attn = hc_mix_fn(
            h,
            self._p("mtp.layers.0.attn_hyper_connection.hc_norm.weight"),
            self._p("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"),
            self._p("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"),
            self._p("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"),
            hc_count=self.hc_count,
            eps=self.eps,
            dense_w8_sim=sim,
        )
        q_gate = self._lin(x_attn, "mtp.layers.0.self_attn.q_proj.weight").view(
            B, T, self.n_heads, 2 * self.head_dim
        )
        q, gate = q_gate.chunk(2, dim=-1)
        k = self._lin(x_attn, "mtp.layers.0.self_attn.k_proj.weight").view(
            B, T, self.n_kv_heads, self.head_dim
        )
        v = self._lin(x_attn, "mtp.layers.0.self_attn.v_proj.weight").view(
            B, T, self.n_kv_heads, self.head_dim
        )
        q = gemma_rms_norm(q, self._p("mtp.layers.0.self_attn.q_norm.weight"), eps=self.eps)
        k = gemma_rms_norm(k, self._p("mtp.layers.0.self_attn.k_norm.weight"), eps=self.eps)
        q, k = apply_partial_neox_rope(
            q, k, positions, rotary_dim=self.rotary_dim, theta=self.rope_theta
        )
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        ).transpose(1, 2)
        y = (y * torch.sigmoid(gate.float()).to(y.dtype)).reshape(B, T, self.n_heads * self.head_dim)
        attn_out = self._lin(y, "mtp.layers.0.self_attn.o_proj.weight")

        h = hc_combine_fn(h, attn_out, inj_attn, hc_count=self.hc_count)

        # Layer 0 MLP HC + 256-expert MoE + shared expert
        x_mlp, inj_mlp = hc_mix_fn(
            h,
            self._p("mtp.layers.0.mlp_hyper_connection.hc_norm.weight"),
            self._p("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"),
            self._p("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"),
            self._p("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"),
            hc_count=self.hc_count,
            eps=self.eps,
            dense_w8_sim=sim,
        )
        mlp_out = run_moe_bf16(
            x_mlp,
            self._p("mtp.layers.0.mlp.gate.weight"),
            self.w_gu_exp,
            self.w_dn_exp,
            self._p("mtp.layers.0.mlp.shared_expert.gate_proj.weight"),
            self._p("mtp.layers.0.mlp.shared_expert.up_proj.weight"),
            self._p("mtp.layers.0.mlp.shared_expert.down_proj.weight"),
            self._p("mtp.layers.0.mlp.shared_expert_gate.weight"),
            top_k=self.top_k,
            dense_w8_sim=sim,
        )

        next_multi = hc_combine_fn(h, mlp_out, inj_mlp, hc_count=self.hc_count)
        sample_h, _ = hc_mix_fn(
            next_multi,
            self._p("mtp.hyper_connection_mixer.hc_norm.weight"),
            self._p("mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
            self._p("mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
            None,
            hc_count=self.hc_count,
            eps=self.eps,
            dense_w8_sim=sim,
        )
        return sample_h, next_multi

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: self._p(k).detach().cpu().contiguous() for k in DENSE_MTP_KEYS}


def topk_kl_loss(
    sample_h: torch.Tensor,
    lm_head_w: torch.Tensor,
    tgt_ids: torch.Tensor,
    tgt_logp: torch.Tensor,
) -> torch.Tensor:
    """Memory-efficient top-64 forward KL loss (teacher -> student) with exact logsumexp."""
    B, T, H = sample_h.shape
    M = B * T
    h_flat = sample_h.reshape(M, H)
    ids_flat = tgt_ids.reshape(M, -1).long()
    p_log = tgt_logp.reshape(M, -1).float()
    p = torch.softmax(p_log, dim=-1)

    # Chunk across tokens to keep vocab logits [chunk, 248320] small in VRAM
    chunk = 512
    total_loss = sample_h.new_zeros((), dtype=torch.float32)
    for i in range(0, M, chunk):
        j = min(M, i + chunk)
        logits = F.linear(h_flat[i:j], lm_head_w).float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        q_log_topk = logits.gather(-1, ids_flat[i:j]) - lse
        # Cross-entropy H(p, q) = -sum(p * log q) (constant H(p) omitted for cleaner grad)
        kl = (p[i:j] * (p_log[i:j] - q_log_topk)).sum(dim=-1)
        total_loss = total_loss + kl.sum()
    return total_loss / M


@torch.no_grad()
def evaluate_mtp(
    mtp: TrainableQwen4MTP,
    seqs: torch.Tensor,
    multi_hidden: torch.Tensor,
    top_ids: torch.Tensor,
    depths: int = 5,
    batch_size: int = 8,
) -> dict[str, float]:
    mtp.eval()
    dev = mtp.lm_head_w.device
    N, T = multi_hidden.shape[0], multi_hidden.shape[1]
    correct = [0] * depths
    chain = [0] * depths
    total = [0] * depths

    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        cur_seqs = seqs[b0:b1].to(dev, dtype=torch.long)  # [B, T+1]
        cur_h = multi_hidden[b0:b1].to(dev)  # [B, T, 8192]
        # Target top-1 tokens: top_ids[:, t, 0] is target's argmax prediction at pos t (predicting pos t+1)
        tgt_top1 = top_ids[b0:b1, :, 0].to(dev, dtype=torch.long)  # [B, T]
        B = cur_h.shape[0]
        # Track chain match starting from every valid position t in 0 .. T - depths - 1
        valid_T = T - depths
        alive = torch.ones((B, valid_T), dtype=torch.bool, device=dev)

        for d in range(depths):
            # Depth d predicts target's prediction at position (t + d + 1):
            # Input token at pos t is the token just emitted at step d (for d=0: target's top-1 at pos t,
            # or ground-truth token seqs[:, t+1]; during rollout we feed drafted argmax from d-1!).
            L = T - 1 - d
            pos = torch.arange(d, d + L, device=dev, dtype=torch.long)
            if d == 0:
                tok_in = cur_seqs[:, 1 : 1 + L]
                h_in = cur_h[:, :L]
            else:
                tok_in = prev_draft[:, :L]
                h_in = prev_h[:, :L]

            sample_h, next_h = mtp.forward_step(tok_in, h_in, pos)
            # Argmax in chunks to avoid huge [B*L, 248320] allocation
            flat_h = sample_h.reshape(-1, mtp.H)
            preds = []
            for i in range(0, flat_h.shape[0], 512):
                logits = F.linear(flat_h[i : i + 512], mtp.lm_head_w)
                preds.append(logits.argmax(dim=-1))
            pred_tok = torch.cat(preds, dim=0).view(B, L)

            tgt = tgt_top1[:, 1 + d : 1 + d + L]
            match = pred_tok[:, :valid_T] == tgt[:, :valid_T]
            alive = alive & match
            correct[d] += int(match.sum().item())
            chain[d] += int(alive.sum().item())
            total[d] += int(B * valid_T)

            prev_draft = pred_tok
            prev_h = next_h

    metrics: dict[str, float] = {}
    exp_tok = 1.0
    for d in range(depths):
        acc = correct[d] / max(1, total[d])
        ch = chain[d] / max(1, total[d])
        metrics[f"d{d+1}_acc"] = round(acc, 4)
        metrics[f"d{d+1}_chain"] = round(ch, 4)
        exp_tok += ch
    metrics["expected_tok_per_step"] = round(exp_tok, 4)
    return metrics


def train_depth5_mtp(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    out_path = Path(args.out)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else (work_dir / "hf_cache")
    idx = ShardedSafetensorsIndex(args.model, cache_dir=cache_dir, max_cache_gb=args.max_cache_gb)
    base_name = args.base_model_name or (Path(args.model).name if idx.local_root else args.model)

    cfg = json.loads((idx.model_dir / "config.json").read_text())["text_config"]
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    _log(
        f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GiB) | "
        f"model={base_name} (L={cfg['num_hidden_layers']}, H={cfg['hidden_size']}, "
        f"E={cfg['num_experts']}, topk={cfg['num_experts_per_tok']})"
    )

    rollout_pt = capture_target_rollouts(
        idx=idx,
        work_dir=work_dir,
        n_seqs=args.n_seqs,
        seq_len=args.seq_len,
        capture_batch=args.capture_batch,
    )
    data = torch.load(rollout_pt, map_location="cpu", weights_only=True)
    seqs = data["seqs"]
    multi_hidden = data["multi_hidden"]
    top_ids = data["top_ids"]
    top_logprobs = data["top_logprobs"]
    N, T = multi_hidden.shape[0], multi_hidden.shape[1]

    n_val = max(32, int(N * 0.10))
    n_train = N - n_val
    _log(f"MTP train={n_train} seqs, val={n_val} seqs, T={T}, depths={args.depths}")

    tr_seqs, va_seqs = seqs[:n_train], seqs[n_train:]
    tr_h, va_h = multi_hidden[:n_train], multi_hidden[n_train:]
    tr_ids, va_ids = top_ids[:n_train], top_ids[n_train:]
    tr_lp, va_lp = top_logprobs[:n_train], top_logprobs[n_train:]

    mtp = TrainableQwen4MTP(idx, cfg, dev, dense_w8_sim=not args.no_dense_w8_sim)
    idx.close()
    n_trainable = sum(p.numel() for p in mtp.parameters())
    _log(
        f"trainable MTP dense params: {n_trainable / 1e6:.2f}M "
        f"(VRAM={torch.cuda.memory_allocated() / 1024**3:.1f} GiB, dense_w8_sim={mtp.dense_w8_sim})"
    )

    base_metrics = evaluate_mtp(mtp, va_seqs, va_h, va_ids, depths=args.depths, batch_size=args.batch_size)
    _log(f"baseline stock MTP: {json.dumps(base_metrics)}")

    best_score = base_metrics["expected_tok_per_step"]
    best_metrics = dict(base_metrics)
    best_state = mtp.export_state_dict()

    opt = torch.optim.AdamW(mtp.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_steps * 0.05))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    depth_weights = [0.8**d for d in range(args.depths)]
    w_sum = sum(depth_weights)
    depth_weights = [w / w_sum for w in depth_weights]

    global_step = 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        mtp.train()
        perm = torch.randperm(n_train)
        running_loss = 0.0
        n_batches = 0

        for b0 in range(0, n_train, args.batch_size):
            bidx = perm[b0 : b0 + args.batch_size]
            cur_seqs = tr_seqs[bidx].to(dev, dtype=torch.long)
            cur_h = tr_h[bidx].to(dev)
            cur_ids = tr_ids[bidx].to(dev)
            cur_lp = tr_lp[bidx].to(dev)

            opt.zero_grad(set_to_none=True)
            loss_total = 0.0

            # Autoregressive K-step rollout with teacher-forced tokens and gradient
            # flowing through multi_hidden for multi-step stability.
            h_state = cur_h
            for d in range(args.depths):
                L = T - 1 - d
                pos = torch.arange(d, d + L, device=dev, dtype=torch.long)
                tok_in = cur_seqs[:, 1 + d : 1 + d + L]
                h_in = h_state[:, :L]
                sample_h, next_h = mtp.forward_step(tok_in, h_in, pos)
                loss_d = topk_kl_loss(
                    sample_h,
                    mtp.lm_head_w,
                    cur_ids[:, 1 + d : 1 + d + L],
                    cur_lp[:, 1 + d : 1 + d + L],
                )
                loss_total = loss_total + depth_weights[d] * loss_d
                h_state = next_h

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            running_loss += float(loss_total.item())
            n_batches += 1

        val_metrics = evaluate_mtp(
            mtp, va_seqs, va_h, va_ids, depths=args.depths, batch_size=args.batch_size
        )
        dt = time.time() - t0
        avg_loss = running_loss / max(1, n_batches)
        score = val_metrics["expected_tok_per_step"]
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        mark = ""
        if score > best_score:
            best_score = score
            best_metrics = dict(val_metrics)
            best_state = mtp.export_state_dict()
            save_file(
                best_state,
                str(work_dir / f"qwen4_mtp_epoch{ep}.safetensors"),
                metadata={
                    "format": "strix_qwen4_mtp_overlay_v1",
                    "base_model": base_name,
                    "depths": str(args.depths),
                    "expected_tok_per_step": f"{score:.4f}",
                    "val_metrics": json.dumps(val_metrics),
                },
            )
            mark = " *BEST*"
        _log(
            f"epoch {ep}/{args.epochs} ({dt:.1f}s, peak_vram={peak_gb:.1f}GiB) "
            f"loss={avg_loss:.4f} val={json.dumps(val_metrics)}{mark}"
        )

    meta = {
        "format": "strix_qwen4_mtp_overlay_v1",
        "base_model": base_name,
        "depths": str(args.depths),
        "expected_tok_per_step": f"{best_score:.4f}",
        "baseline_tok_per_step": f"{base_metrics['expected_tok_per_step']:.4f}",
        "baseline_metrics": json.dumps(base_metrics),
        "val_metrics": json.dumps(best_metrics),
        "dense_w8_sim": str(mtp.dense_w8_sim),
    }
    save_file(best_state, str(out_path), metadata=meta)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    mb = out_path.stat().st_size / (1024**2)
    _log(
        f"wrote {out_path} ({mb:.1f} MiB, expected_tok_per_step={best_score:.4f}, "
        f"baseline={base_metrics['expected_tok_per_step']:.4f}, sha256={sha})"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Clean-room Depth-5 MTP distillation for Qwen4-35B-A3B / Agent-Venus-35B / Agent-Venus-125B"
    )
    p.add_argument("--model", required=True, help="Local model dir OR Hugging Face repo ID")
    p.add_argument("--work-dir", required=True, help="Cache & checkpoint working directory")
    p.add_argument("--out", required=True, help="Output overlay .safetensors path")
    p.add_argument("--cache-dir", default="", help="Local SSD dir for streamed HF shards (default: <work-dir>/hf_cache)")
    p.add_argument("--max-cache-gb", type=float, default=40.0, help="LRU local SSD budget for streamed HF shards")
    p.add_argument("--base-model-name", default="", help="Optional metadata override for base_model")
    p.add_argument("--n-seqs", type=int, default=1536)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--capture-batch", type=int, default=16)
    p.add_argument("--depths", type=int, default=5)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--no-dense-w8-sim", action="store_true")
    args = p.parse_args()
    train_depth5_mtp(args)


if __name__ == "__main__":
    main()
