# SPDX-License-Identifier: GPL-3.0-only
"""Streaming BF16 -> Universal `compressed-tensors` (W4A16 + RCO W8A16-G128)
GSQ-RCO + Act-Order GPTQ + Stage-3 KL-QAD + FP8 PLE + Baked Depth-5 MTP
calibrator for Qwen4-35B-A3B and Qwen3.8-Flash-Next on Colab G4 (96 GB) / A100.

Key features:
  - Streams BF16 safetensors shards from Hugging Face Hub on demand with an
    LRU local SSD budget (`--max-cache-gb 40`), so even 335 GB
    `Qwen/Qwen3.8-Flash-Next` never exceeds ~40 GB of Colab local disk!
  - Computes exact BF16 PLE n-gram lookups on CPU while measuring global
    PLE amax for FP8 (`float8_e4m3fn`) PLE export (38 -> 19 GB on Qwen4,
    96 -> 48 GB on Flash-Next).
  - Stage 1: Layer-by-layer Act-Order GPTQ W4A16 on all 256 / 512 routed
    experts + GSQ W4A16-g32 on dense projections (with fast grouped-MM W4
    experts active so GSQ compensates for expert error) + RCO sensitivity.
  - Stage 3: End-to-end Scale + RMSNorm KL-QAD against true BF16 teacher
    top-64 logits on G4 96 GB (all 40L / 48L packed weights resident in VRAM
    with `torch._grouped_mm` + gradient checkpointing + Drive checkpointing).
  - Export: Universal stock-vLLM `compressed-tensors` checkpoint with FP8 PLE,
    automatic Depth-5 MTP baking (`qwen4-mtp-d5.safetensors` for Qwen4), and
    optional direct shard-by-shard upload to a private Hugging Face repo
    (`--hf-repo asf0/<Name>`) so 125 GB Flash-Next needs ZERO Google Drive
    space for the final checkpoint!

Usage on Colab G4 (96 GB):
  # Qwen4-35B-A3B (with baked Depth-5 MTP + FP8 PLE -> ~43 GiB):
  python3 /content/colab_qwen4_gsq_rco.py \
      --preset qwen4-35b \
      --drive-dir /content/drive/MyDrive/strix-quants \
      --hf-repo asf0/Qwen4-35B-A3B-GSQ-W4A16

  # Qwen3.8-Flash-Next (streaming 335 GB BF16 -> ~118 GiB, direct HF upload):
  python3 /content/colab_qwen4_gsq_rco.py \
      --preset flash-next \
      --drive-dir /content/drive/MyDrive/strix-quants \
      --hf-repo asf0/Qwen3.8-Flash-Next-GSQ-W4A16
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
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _log(msg: str) -> None:
    print(f"[qwen4-gsq {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _safe_save_safetensors(tensors: dict[str, torch.Tensor], dst: Path, local_tmp_dir: Path) -> None:
    """Serialize safetensors on local SSD first, then copy to Drive FUSE.
    Avoids safetensors-rust `.tmpXXXXXX` atomic-rename I/O errors (os error 2) on Colab Google Drive FUSE.
    """
    local_tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = local_tmp_dir / f".staging_{dst.name}"
    save_file(tensors, str(tmp_p))
    try:
        for attempt in range(3):
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(tmp_p), str(dst))
                return
            except OSError as exc:
                if attempt == 2:
                    raise
                _log(f"  warning: copy {dst.name} to {dst.parent} failed ({exc}); retrying in 2s...")
                time.sleep(2.0)
    finally:
        if tmp_p.exists():
            tmp_p.unlink()


# ---------------------------------------------------------------------------
# 1. Presets & fused-unit / ignore definitions (matched to vLLM qwen4_exp)
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict] = {
    "qwen4-35b": {
        "repo_id": "Qwen/Qwen4-35B-A3B",
        "out_name": "Qwen4-35B-A3B-GSQ-W4A16",
        "expert_group_size": 32,
        "default_mtp_overlay": "hf://asf0/Qwen4-35B-A3B-Strix-Overlays/qwen4-mtp-d5.safetensors",
    },
    "flash-next": {
        "repo_id": "Qwen/Qwen3.8-Flash-Next",
        "out_name": "Qwen3.8-Flash-Next-GSQ-W4A16",
        "expert_group_size": 64,
        "default_mtp_overlay": "",
    },
    "agent-venus-35b": {
        "repo_id": "inclusionAI/Agent-Venus-35BA3B",
        "out_name": "Agent-Venus-35BA3B-GSQ-W4A16",
        "expert_group_size": 32,
        "default_mtp_overlay": "",
    },
    "agent-venus-125b": {
        "repo_id": "inclusionAI/Agent-Venus-125BA6B",
        "out_name": "Agent-Venus-125BA6B-GSQ-W4A16",
        "expert_group_size": 64,
        "default_mtp_overlay": "",
    },
}

# Every fused unit matches `Qwen4ExpForCausalLM.packed_modules_mapping`
FUSED_UNITS: dict[str, list[str]] = {
    "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "o_proj": ["self_attn.o_proj"],
    "in_proj_qkvz": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
    "gdn_out": ["linear_attn.out_proj"],
    "shared_gu": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
    "shared_dn": ["mlp.shared_expert.down_proj"],
}

IGNORE_PATTERNS: list[str] = [
    "lm_head",
    "re:.*embed_tokens.*",
    "re:.*visual.*",
    "re:.*vision.*",
    "re:.*mtp.*",
    "re:.*\\.ple\\..*",
    "re:.*hyper_connection.*",
    "re:.*indexer.*",
    "re:.*in_proj_a$",
    "re:.*in_proj_b$",
    "re:.*shared_expert_gate$",
    "re:.*\\.gate$",
]


# ---------------------------------------------------------------------------
# 2. Streaming HF / Local Safetensors Reader (bounded SSD cache!)
# ---------------------------------------------------------------------------


class HFShardStream:
    """Lazy safetensors reader supporting either a local model dir OR on-demand
    streaming from Hugging Face Hub with an LRU disk cache (`max_cache_gb`).
    """

    def __init__(
        self,
        repo_or_dir: str,
        cache_dir: Path,
        max_cache_gb: float = 40.0,
    ) -> None:
        self.repo_or_dir = repo_or_dir
        self.local_root: Path | None = Path(repo_or_dir) if Path(repo_or_dir).is_dir() else None
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_bytes = int(max_cache_gb * (1024**3))
        self._handles: OrderedDict[str, object] = OrderedDict()
        self._downloaded: OrderedDict[str, int] = OrderedDict()  # fname -> bytes

        if self.local_root is not None:
            self.meta_dir = self.local_root
        else:
            from huggingface_hub import HfApi, hf_hub_download

            self.meta_dir = self.cache_dir / "meta"
            self.meta_dir.mkdir(parents=True, exist_ok=True)
            api = HfApi()
            files = api.list_repo_files(repo_or_dir)
            for fn in files:
                if fn.endswith(".safetensors") or "/" in fn:
                    continue
                dst = self.meta_dir / fn
                if not dst.exists():
                    hf_hub_download(repo_or_dir, filename=fn, local_dir=str(self.meta_dir))

        idx_path = self.meta_dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(f"Missing {idx_path}")
        self.index_raw: dict = json.loads(idx_path.read_text())
        self.weight_map: dict[str, str] = self.index_raw["weight_map"]
        self.shard_to_keys: dict[str, list[str]] = {}
        for k, sf in self.weight_map.items():
            self.shard_to_keys.setdefault(sf, []).append(k)
        # Seed LRU tracker with any shards already cached on local SSD from an earlier run
        shards_dir = self.cache_dir / "shards"
        if self.local_root is None and shards_dir.is_dir():
            for existing in sorted(shards_dir.glob("*.safetensors"), key=lambda x: x.stat().st_mtime):
                self._downloaded[existing.name] = existing.stat().st_size

    def _ensure_shard(self, fname: str) -> Path:
        if self.local_root is not None:
            return self.local_root / fname
        p = self.cache_dir / "shards" / fname
        if p.exists():
            if fname in self._downloaded:
                self._downloaded.move_to_end(fname, last=True)
            else:
                self._downloaded[fname] = p.stat().st_size
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        # Evict oldest shards if over budget before downloading
        while self._downloaded and sum(self._downloaded.values()) > self.max_cache_bytes:
            old_fn, _ = self._downloaded.popitem(last=False)
            self._handles.pop(old_fn, None)
            old_p = self.cache_dir / "shards" / old_fn
            if old_p.exists():
                old_p.unlink()
        from huggingface_hub import hf_hub_download

        hf_hub_download(self.repo_or_dir, filename=fname, local_dir=str(self.cache_dir / "shards"))
        sz = p.stat().st_size if p.exists() else 0
        self._downloaded[fname] = sz
        return p

    def _open(self, fname: str):
        h = self._handles.get(fname)
        if h is not None:
            self._handles.move_to_end(fname)
            return h
        if len(self._handles) >= 8:
            self._handles.popitem(last=False)
        p = self._ensure_shard(fname)
        h = safe_open(str(p), framework="pt", device="cpu")
        self._handles[fname] = h
        return h

    def evict_shard(self, fname: str) -> None:
        self._handles.pop(fname, None)
        if self.local_root is None:
            self._downloaded.pop(fname, None)
            p = self.cache_dir / "shards" / fname
            if p.exists():
                p.unlink()

    def prefetch_prefix(self, prefix: str) -> None:
        """Download all shards needed for keys starting with `prefix` (skipping huge PLE n-gram tables)."""
        if self.local_root is not None:
            return
        needed: list[str] = []
        seen: set[str] = set()
        for k, sf in self.weight_map.items():
            if not k.startswith(prefix):
                continue
            if "ple_embedding.ngram_embedding." in k:
                continue
            if sf not in seen:
                seen.add(sf)
                needed.append(sf)
        for sf in needed:
            self._ensure_shard(sf)

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        fname = self.weight_map[key]
        t = self._open(fname).get_tensor(key)
        return t.to(device) if str(device) != "cpu" else t

    def get_bf16(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        return self.get(key, device=device).to(torch.bfloat16)

    def shards_for_keys(self, keys: list[str]) -> list[str]:
        return sorted({self.weight_map[k] for k in keys if k in self.weight_map})

    def close(self) -> None:
        self._handles.clear()


# ---------------------------------------------------------------------------
# 3. Quantization primitives (exact `compressed-tensors` pack-quantized)
# ---------------------------------------------------------------------------


def pack_sym_int_to_int32(q_signed: torch.Tensor, num_bits: int) -> torch.Tensor:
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
    assert num_bits in (4, 8)
    orig_prefix = packed.shape[:-1]
    Kp = packed.shape[-1]
    pf = 32 // num_bits
    bias = 1 << (num_bits - 1)
    mask = (1 << num_bits) - 1
    p = packed.to(torch.int64)
    cols = [((p >> (num_bits * i)) & mask) - bias for i in range(pf)]
    return torch.stack(cols, dim=-1).reshape(*orig_prefix, Kp * pf).to(torch.int8).contiguous()


CLIP_RATIOS: tuple[float, ...] = (
    1.00, 0.96, 0.92, 0.88, 0.85, 0.82, 0.79, 0.76,
    0.73, 0.70, 0.67, 0.64, 0.61, 0.58, 0.55, 0.52,
)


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
        for mult in CLIP_RATIOS:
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


@torch.no_grad()
def _group_scale_w4_h(w_g: torch.Tensor, h_diag_g: torch.Tensor | None) -> torch.Tensor:
    """Hessian-weighted 16-point clip search for symmetric INT4 [-8, 7] with BF16 scale.
    w_g: [..., group_size] float32, h_diag_g: [..., group_size] float32 or None.
    Returns BF16 scale tensor of shape [...].
    """
    amax = w_g.abs().amax(dim=-1, keepdim=True)
    weight = None
    if h_diag_g is not None:
        weight = h_diag_g.clamp_min(0.0)
        dead = weight.sum(dim=-1, keepdim=True) <= 0
        weight = torch.where(dead, torch.ones_like(weight), weight)
    best_err = None
    best_s = None
    for r in CLIP_RATIOS:
        s_bf = (amax * (r / 7.0)).clamp_min(1e-8).to(torch.bfloat16)
        sf = s_bf.float()
        err = (w_g / sf).round().clamp(-8.0, 7.0).mul(sf).sub(w_g).square()
        if weight is not None:
            err = err * weight
        err_sum = err.sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err = err_sum
            best_s = s_bf
        else:
            better = err_sum < best_err
            best_err = torch.where(better, err_sum, best_err)
            best_s = torch.where(better, s_bf, best_s)
    return best_s.squeeze(-1).contiguous()


@torch.no_grad()
def _search_swiglu_smooth(
    w2_bf16: torch.Tensor,
    act_rms: torch.Tensor,
    counts: torch.Tensor,
    group_size: int,
    alphas: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8),
    clamp: tuple[float, float] = (0.25, 4.0),
    w_balance: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel SwiGLU up/down diagonal folding search (zero runtime overhead).
    w2_bf16: [E, H, I], act_rms: [E, I] float32, counts: [E] float32/int.
    When `w_balance=True`, searches a superset of (alpha_act, alpha_w) pairs balancing
    both activation RMS and down_proj column weight RMS (guaranteed <= baseline error).
    Returns (best_s [E, I] float32, best_alpha [E] float32).
    """
    w2_f = w2_bf16.float()
    E, H, I = w2_f.shape
    ng = I // group_size
    dead = counts.to(w2_f.device) <= 0
    act_clamped = act_rms.clamp_min(1e-6)
    med = act_clamped.median(dim=1, keepdim=True).values
    act_rms_sq = act_rms.square().unsqueeze(1)
    base_a = act_clamped / med

    if w_balance:
        w_col_rms = w2_f.square().mean(dim=1).sqrt().clamp_min(1e-6)
        med_w = w_col_rms.median(dim=1, keepdim=True).values
        base_w = w_col_rms / med_w
        candidates: list[tuple[float, float]] = [(a, 0.0) for a in alphas] + [
            (0.0, 0.5),
            (0.25, 0.5),
            (0.35, 0.35),
            (0.5, 0.25),
            (0.5, 0.5),
            (0.65, 0.35),
            (0.65, 0.5),
            (0.8, 0.4),
        ]
    else:
        base_w = None
        candidates = [(a, 0.0) for a in alphas]

    best_err = torch.full((E,), float("inf"), device=w2_f.device)
    best_s = torch.ones_like(act_rms)
    best_alpha = torch.zeros(E, device=w2_f.device)
    for alpha_a, alpha_w in candidates:
        if alpha_w == 0.0 or base_w is None:
            s = base_a.pow(alpha_a).clamp(clamp[0], clamp[1])
        else:
            s = (base_a.pow(alpha_a) / base_w.pow(alpha_w)).clamp(clamp[0], clamp[1])
        s[dead] = 1.0
        w2_g = torch.empty(E * ng, H, group_size, dtype=w2_f.dtype, device=w2_f.device)
        w2_g.view(E, ng, H, group_size).copy_(w2_f.view(E, H, ng, group_size).permute(0, 2, 1, 3))
        w2_g.mul_(s.view(E, ng, group_size).unsqueeze(1).reshape(E * ng, 1, group_size))
        hd = (act_rms / s).square().view(E, 1, ng, group_size).transpose(1, 2).reshape(E * ng, 1, group_size)
        sg = _group_scale_w4_h(w2_g, hd).float().unsqueeze(-1)
        w2_g.div_(sg).round_().clamp_(-8.0, 7.0).mul_(sg)
        q = w2_g.view(E, ng, H, group_size).permute(0, 2, 1, 3).reshape(E, H, I)
        err = q.div_(s.unsqueeze(1)).sub_(w2_f).square_().mul_(act_rms_sq).sum(dim=(1, 2))
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better.unsqueeze(1), s, best_s)
        best_alpha = torch.where(better, torch.full_like(best_alpha, alpha_a), best_alpha)
    best_s = torch.where(dead.unsqueeze(1), torch.ones_like(best_s), best_s)
    best_alpha = torch.where(dead, torch.zeros_like(best_alpha), best_alpha)
    return best_s, best_alpha


@torch.no_grad()
def _apply_qep_update_batched(
    W_bf16: torch.Tensor,
    H_reg: torch.Tensor,
    C_reg: torch.Tensor,
    damp: torch.Tensor,
    alpha: float,
    max_rel: float = 0.15,
) -> tuple[torch.Tensor, float]:
    """Quantization Error Propagation (QEP) weight correction for batched experts.

    Solves min_{W*} ||W* X_stu - W X_ref||_F^2 -> W* = W + alpha * W @ C_reg @ H_damped^{-1},
    where H_reg = (X_stu^T X_stu + lam * H_prior) / (cnt + lam) and C_reg = (X_ref - X_stu)^T X_stu / (cnt + lam).
    Includes per-expert Frobenius trust-region cap ||dW||_F <= max_rel * ||W||_F.
    """
    B, _N, K = W_bf16.shape
    dev = W_bf16.device
    diag_mean = torch.diagonal(H_reg, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-8)
    eye = torch.eye(K, dtype=torch.float32, device=dev).unsqueeze(0)
    H_d = H_reg + (damp * diag_mean).unsqueeze(-1) * eye
    L, info = torch.linalg.cholesky_ex(H_d)
    if (info != 0).any():
        H_d = H_reg + (0.10 * diag_mean).unsqueeze(-1) * eye
        L, info2 = torch.linalg.cholesky_ex(H_d)
        if (info2 != 0).any():
            H_d = H_reg + (0.50 * diag_mean).unsqueeze(-1) * eye
            L = torch.linalg.cholesky(H_d)
    Z = torch.cholesky_solve(C_reg.transpose(-2, -1), L)  # [B, K, K] = H_d^{-1} @ C_reg^T
    W_f = W_bf16.float()
    dW = float(alpha) * torch.bmm(W_f, Z.transpose(-2, -1))
    w_norm = W_f.flatten(1).norm(dim=1).clamp_min(1e-8)
    dw_norm = dW.flatten(1).norm(dim=1)
    scale_cap = (float(max_rel) * w_norm / dw_norm.clamp_min(1e-8)).clamp_max(1.0).view(B, 1, 1)
    dW_eff = dW * scale_cap
    mean_rel = float((dW_eff.flatten(1).norm(dim=1) / w_norm).mean().item())
    return (W_f + dW_eff).to(torch.bfloat16), mean_rel


@torch.no_grad()
def _block_actorder_perm(diag_orig: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-preserving Act-Order permutation for static contiguous groups (100% Marlin compatible, zero g_idx).
    Orders groups by descending max(diag(H)) AND orders columns inside each group by descending diag(H).
    diag_orig: [B, K] -> returns (col_perm [B, K], group_perm [B, K // group_size]).
    """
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
    """Blocked vectorized Hessian Coordinate Descent + exact full-H_gg BF16 scale re-solve.
    Monotonically non-increasing in tr((W_hat - W_orig) H_damped (W_hat - W_orig)^T).
    """
    if cd_passes <= 0:
        return Q_int, s_bf16
    B, N, K = W_orig.shape
    G_num = K // group_size
    Q_f = Q_int.float()
    s_out = s_bf16.clone()
    W_hat = (Q_f.view(B, N, G_num, group_size) * s_out.float().unsqueeze(-1)).view(B, N, K)

    for _ in range(cd_passes):
        Grad = torch.bmm(W_hat - W_orig, H_damped)
        for g in range(G_num):
            i1 = g * group_size
            i2 = i1 + group_size
            s_g = s_out[:, :, g].float()
            s_g_safe = s_g.clamp_min(1e-12)
            G_blk = Grad[:, :, i1:i2].clone()
            H_blk = H_damped[:, i1:i2, i1:i2]
            dW_blk = torch.zeros_like(G_blk)
            for u in range(group_size):
                col = i1 + u
                h_uu = H_blk[:, u, u].unsqueeze(1).clamp_min(1e-12)
                w_old = W_hat[:, :, col]
                w_star = w_old - G_blk[:, :, u] / h_uu
                q_new = torch.round(w_star / s_g_safe).clamp(-8.0, 7.0)
                w_new = q_new * s_g
                delta = w_new - w_old
                Q_f[:, :, col] = q_new
                W_hat[:, :, col] = w_new
                dW_blk[:, :, u].add_(delta)
                G_blk.add_(delta.unsqueeze(2) * H_blk[:, u, :].unsqueeze(1))

            # Exact closed-form full-H_gg BF16 scale update (accept strictly decreasing steps only)
            q_g = Q_f[:, :, i1:i2]
            num = (G_blk * q_g).sum(dim=-1)
            denom = (torch.bmm(q_g, H_blk) * q_g).sum(dim=-1)
            ds_cont = torch.where(denom > 1e-12, -num / denom.clamp_min(1e-12), torch.zeros_like(num))
            s_cand = (s_g + ds_cont).clamp_min(1e-8).to(torch.bfloat16)
            ds = s_cand.float() - s_g
            dL = ds * num + 0.5 * ds * ds * denom
            accept = dL < -1e-12
            ds_eff = torch.where(accept, ds, torch.zeros_like(ds))
            s_out[:, :, g] = torch.where(accept, s_cand, s_out[:, :, g])
            dW_s = ds_eff.unsqueeze(-1) * q_g
            W_hat[:, :, i1:i2].add_(dW_s)
            dW_blk.add_(dW_s)

            Grad.baddbmm_(dW_blk, H_damped[:, i1:i2, :])

    return Q_f.to(torch.int8).contiguous(), s_out.contiguous()


@torch.no_grad()
def quantize_gptq_w4_sym(
    w: torch.Tensor,
    H: torch.Tensor | None,
    group_size: int = 32,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-group dynamic H-scale GPTQ W4A16 symmetric [-8, 7] (matches libstrix gptq_experts.py)."""
    if H is None:
        return quantize_rtn_sym(w, num_bits=4, group_size=group_size, mse_grid=True)
    N, K = w.shape
    Wf = w.float().clone()
    Hf = H.float().clone()
    diag_orig = torch.diag(Hf).clamp_min(0.0).clone()
    if float(diag_orig.max().item()) <= 1e-12:
        return quantize_rtn_sym(w, num_bits=4, group_size=group_size, mse_grid=True)

    hd = Hf.diagonal()
    dead = hd <= 0
    hd[dead] = 1.0
    Wf[:, dead] = 0.0

    mean_d = max(float(hd.mean().item()), 1e-8)
    added = damp
    hd.add_(added * mean_d)
    Hinv_U = None
    for attempt in range(4):
        try:
            L_chol = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L_chol)
            Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            if attempt == 3:
                return quantize_rtn_sym(w, num_bits=4, group_size=group_size, mse_grid=True)
            hd.add_((9.0 * added) * mean_d)
            added *= 10.0

    Q_int = torch.empty((N, K), dtype=torch.int8, device=w.device)
    s_bf16 = torch.empty((N, K // group_size), dtype=torch.bfloat16, device=w.device)
    block = max(128, group_size)
    assert block % group_size == 0
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        cnt = i2 - i1
        W1 = Wf[:, i1:i2].clone()
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv_U[i1:i2, i1:i2]
        sc_f = None
        for j in range(cnt):
            col = i1 + j
            if col % group_size == 0:
                s_g = _group_scale_w4_h(W1[:, j : j + group_size], diag_orig[col : col + group_size].unsqueeze(0))
                s_bf16[:, col // group_size] = s_g
                sc_f = s_g.float()
            col_w = W1[:, j]
            q_i = torch.round(col_w / sc_f).clamp(-8.0, 7.0)
            Q_int[:, col] = q_i.to(torch.int8)
            e = (col_w - q_i * sc_f) / Hinv1[j, j]
            Err1[:, j] = e
            if j + 1 < cnt:
                W1[:, j + 1 :] -= e.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
        if i2 < K:
            Wf[:, i2:] -= Err1 @ Hinv_U[i1:i2, i2:]

    return Q_int.contiguous(), s_bf16.contiguous()


@torch.no_grad()
def quantize_gptq_w4_sym_batched(
    w: torch.Tensor,
    H: torch.Tensor | None,
    group_size: int = 32,
    damp: torch.Tensor | float = 0.01,
    intra_actorder: bool = False,
    cd_passes: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched static-group dynamic H-scale GPTQ W4A16 symmetric [-8, 7] over B experts in parallel.
    Optional `intra_actorder=True` applies block-preserving group+intra-group Act-Order (zero g_idx,
    100% Marlin-compatible). Optional `cd_passes > 0` runs blocked vectorized Hessian Coordinate
    Descent + exact full-H_gg BF16 scale refinement after GPTQ.
    w: [B, N, K], H: [B, K, K] or None, damp: scalar or [B, 1] float32.
    Returns (Q_int [B, N, K] int8, s_bf16 [B, N, K // group_size] bf16).
    """
    B, N, K = w.shape
    if H is None:
        qs, ss = [], []
        for bi in range(B):
            qb, sb = quantize_rtn_sym(w[bi], num_bits=4, group_size=group_size, mse_grid=True)
            qs.append(qb)
            ss.append(sb)
        return torch.stack(qs, dim=0), torch.stack(ss, dim=0)

    Wf = w.float().clone()
    Hf = H.float().clone()
    diag_orig = torch.diagonal(Hf, dim1=1, dim2=2).clamp_min(0.0).clone()  # [B, K]
    zero_exp = diag_orig.amax(dim=-1) <= 1e-12  # [B]

    hd = torch.diagonal(Hf, dim1=1, dim2=2)
    dead = hd <= 0
    hd[dead] = 1.0
    Wf.masked_fill_((dead & ~zero_exp.unsqueeze(1)).unsqueeze(1), 0.0)

    col_perm: torch.Tensor | None = None
    g_perm: torch.Tensor | None = None
    if intra_actorder:
        col_perm, g_perm = _block_actorder_perm(diag_orig, group_size)
        idx_r = col_perm.unsqueeze(2).expand(B, K, K)
        idx_c = col_perm.unsqueeze(1).expand(B, K, K)
        Hf = torch.gather(torch.gather(Hf, 1, idx_r), 2, idx_c).contiguous()
        Wf = torch.gather(Wf, 2, col_perm.unsqueeze(1).expand(B, N, K)).contiguous()
        diag_orig = torch.gather(diag_orig, 1, col_perm).contiguous()
        hd = torch.diagonal(Hf, dim1=1, dim2=2)

    mean_d = hd.mean(dim=1, keepdim=True).clamp_min(1e-8)
    if isinstance(damp, torch.Tensor):
        damp_t = damp.to(device=w.device, dtype=torch.float32).view(B, 1)
    else:
        damp_t = torch.full((B, 1), float(damp), device=w.device, dtype=torch.float32)
    added = damp_t.clone()
    hd.add_(added * mean_d)

    Hinv_U = None
    if getattr(torch.version, "hip", None) is not None:
        # ROCm rocSOLVER batched 3D cholesky_inverse/TRSM can hit HSA memory faults on gfx1201;
        # compute per-expert 2D Cholesky cleanly (identical math, <2 ms per mini-batch).
        Hinv_U = torch.empty_like(Hf)
        eye_k = torch.eye(K, dtype=torch.float32, device=w.device)
        for bi in range(B):
            h_i = Hf[bi]
            md_i = float(mean_d[bi, 0].item())
            add_i = float(damp_t[bi, 0].item())
            ok = False
            for attempt in range(4):
                try:
                    L_i = torch.linalg.cholesky(h_i)
                    Hinv_i = torch.cholesky_inverse(L_i)
                    Hinv_U[bi] = torch.linalg.cholesky(Hinv_i, upper=True)
                    ok = True
                    break
                except (torch.linalg.LinAlgError, RuntimeError):
                    h_i.diagonal().add_((9.0 * add_i) * md_i)
                    add_i *= 10.0
            if not ok:
                Hinv_U[bi] = eye_k
    else:
        for attempt in range(4):
            try:
                L_chol = torch.linalg.cholesky(Hf)
                Hinv = torch.cholesky_inverse(L_chol)
                Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
                del L_chol, Hinv
                break
            except (torch.linalg.LinAlgError, RuntimeError):
                if attempt == 3:
                    qs, ss = [], []
                    for bi in range(B):
                        qb, sb = quantize_gptq_w4_sym(w[bi], H[bi], group_size=group_size, damp=float(damp_t[bi, 0].item()))
                        qs.append(qb)
                        ss.append(sb)
                    return torch.stack(qs, dim=0), torch.stack(ss, dim=0)
                hd.add_((9.0 * added) * mean_d)
                added = added * 10.0

    Wf_orig = Wf.clone() if cd_passes > 0 else None
    Q_int = torch.empty((B, N, K), dtype=torch.int8, device=w.device)
    s_bf16 = torch.empty((B, N, K // group_size), dtype=torch.bfloat16, device=w.device)
    block = max(128, group_size)
    assert block % group_size == 0
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        cnt = i2 - i1
        W1 = Wf[:, :, i1:i2].clone()
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv_U[:, i1:i2, i1:i2]
        sc_f = None
        for j in range(cnt):
            col = i1 + j
            if col % group_size == 0:
                s_g = _group_scale_w4_h(W1[:, :, j : j + group_size], diag_orig[:, col : col + group_size].unsqueeze(1))
                s_bf16[:, :, col // group_size] = s_g
                sc_f = s_g.float()
            col_w = W1[:, :, j]
            q_i = torch.round(col_w / sc_f).clamp(-8.0, 7.0)
            Q_int[:, :, col] = q_i.to(torch.int8)
            e = (col_w - q_i * sc_f) / Hinv1[:, j, j].unsqueeze(1)
            Err1[:, :, j] = e
            if j + 1 < cnt:
                W1[:, :, j + 1 :] -= e.unsqueeze(2) * Hinv1[:, j, j + 1 :].unsqueeze(1)
        if i2 < K:
            Wf[:, :, i2:] -= torch.bmm(Err1, Hinv_U[:, i1:i2, i2:])

    del Hinv_U
    if cd_passes > 0 and Wf_orig is not None:
        Q_int, s_bf16 = _cd_refine_w4_batched(Wf_orig, Hf, Q_int, s_bf16, group_size=group_size, cd_passes=cd_passes)
        del Wf_orig

    if col_perm is not None and g_perm is not None:
        Q_unp = torch.empty_like(Q_int)
        Q_unp.scatter_(2, col_perm.unsqueeze(1).expand(B, N, K), Q_int)
        s_unp = torch.empty_like(s_bf16)
        s_unp.scatter_(2, g_perm.unsqueeze(1).expand(B, N, K // group_size), s_bf16)
        Q_int, s_bf16 = Q_unp, s_unp

    if bool(zero_exp.any().item()):
        for bi in torch.nonzero(zero_exp, as_tuple=False).flatten().tolist():
            qb, sb = quantize_rtn_sym(w[bi], num_bits=4, group_size=group_size, mse_grid=True)
            Q_int[bi] = qb
            s_bf16[bi] = sb

    return Q_int.contiguous(), s_bf16.contiguous()


class GSQLinearW4(nn.Module):
    def __init__(self, w_bf16: torch.Tensor, group_size: int = 32) -> None:
        super().__init__()
        w_bf16 = w_bf16.detach().to(torch.bfloat16)
        N, K = w_bf16.shape
        self.N, self.K = N, K
        self.group_size = group_size
        q_init, s_init = quantize_rtn_sym(w_bf16, num_bits=4, group_size=group_size, mse_grid=True)
        z_init = (
            w_bf16.float().view(N, K // group_size, group_size) / s_init.float().clamp_min(1e-8).unsqueeze(-1)
        ).view(N, K)
        self.z = nn.Parameter(z_init)
        self.register_buffer("s_init", s_init.float())
        self.s_delta = nn.Parameter(torch.zeros_like(self.s_init))
        self.register_buffer("rtn_q", q_init)
        self.register_buffer("rtn_s", s_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_eff = self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_bf16 = s_eff.to(torch.bfloat16)
        s_ste = s_eff + (s_bf16.float() - s_eff).detach()
        zg = self.z.view(self.N, self.K // self.group_size, self.group_size)
        q_val = torch.round(zg).clamp(-8.0, 7.0)
        q_ste = zg + (q_val - zg).detach()
        w_eff = (q_ste * s_ste.unsqueeze(-1)).view(self.N, self.K).to(torch.bfloat16)
        return F.linear(x, w_eff)

    @torch.no_grad()
    def export_quant(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = (self.s_init * (1.0 + self.s_delta).clamp(0.5, 2.0)).to(torch.bfloat16).contiguous()
        zg = self.z.view(self.N, self.K // self.group_size, self.group_size)
        q = torch.round(zg).clamp(-8.0, 7.0).to(torch.int8).view(self.N, self.K).contiguous()
        return q, s


class FrozenScaleCTLinear(nn.Module):
    def __init__(self, q_packed: torch.Tensor, s_bf16: torch.Tensor, num_bits: int, group_size: int) -> None:
        super().__init__()
        self.num_bits = num_bits
        self.group_size = group_size
        self.register_buffer("q_packed", q_packed)
        self.register_buffer("s_init", s_bf16.to(torch.bfloat16))
        self.s_delta = nn.Parameter(torch.zeros(s_bf16.shape, dtype=torch.float32, device=q_packed.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_signed = unpack_int32_to_sym_int(self.q_packed, self.num_bits)
        N, K = q_signed.shape
        s_eff = self.s_init.float() * (1.0 + self.s_delta).clamp(0.5, 2.0)
        s_bf16 = s_eff.to(torch.bfloat16)
        s_ste = (s_eff + (s_bf16.float() - s_eff).detach()).to(torch.bfloat16)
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
            x_ref = x.detach().clone().requires_grad_(True)
            chunks = [F.linear(x_ref[a:b], w[e]) for e, (a, b) in enumerate([(0, 5), (5, 5), (5, 11), (11, 16)]) if b > a]
            y_ref = torch.cat(chunks, dim=0)
            y_ref.sum().backward()
            ok = (
                (y.detach() - y_ref.detach()).abs().max().item() < 5e-2
                and (x.grad - x_ref.grad).abs().max().item() < 5e-2
            )
        _GROUPED_MM_OK = bool(ok)
        _log(f"FrozenPackedExpertsW4: torch._grouped_mm self-test {'PASSED (fast path enabled)' if ok else 'FAILED'}")
    except Exception as exc:
        _log(f"FrozenPackedExpertsW4: torch._grouped_mm unavailable ({exc!r}), using fallback")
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
    packed: torch.Tensor, scale: torch.Tensor, group_size: int, num_bits: int = 4
) -> torch.Tensor:
    scale_bf = scale.to(torch.bfloat16)
    deq_fn, _ = _get_compiled_expert_fns(group_size, num_bits, packed.device)
    if deq_fn is not None:
        return deq_fn(packed, scale_bf)
    E, N, Kp = packed.shape
    K = Kp * (32 // num_bits)
    w = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed.device)
    chunk_e = max(1, min(E, 32))
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        q_i8 = _unpack_experts_wn_i8(packed[e0:e1], group_size, num_bits=num_bits)
        w[e0:e1].copy_((q_i8.to(torch.bfloat16) * scale_bf[e0:e1].unsqueeze(-1)).reshape(e1 - e0, N, K))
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
    chunk_e = max(1, min(E, 32))
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        q_i8 = _unpack_experts_wn_i8(packed[e0:e1], group_size, num_bits=num_bits)
        grad_m[e0:e1] = (dw_g[e0:e1].float() * q_i8.float()).sum(dim=-1) * s_init[e0:e1].float()
    return grad_m


@torch.no_grad()
def _dequant_experts_w4_3d(packed: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    return _dequant_experts_wn_3d_fast(packed, scale, group_size, num_bits=4)


def _clip_grad_norm_multidev(params: list[nn.Parameter], max_norm: float) -> None:
    """Vectorized global L2 gradient clipping across 1 or 2 GPUs (1 sync per device via _foreach_norm)."""
    by_dev: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for p in params:
        if p.grad is not None:
            by_dev.setdefault((p.grad.device, p.grad.dtype), []).append(p.grad.detach())
    if not by_dev:
        return
    sq_total = 0.0
    for grads in by_dev.values():
        norms = torch._foreach_norm(grads, 2.0)
        sq_total += float(torch.stack([n.float() for n in norms]).pow(2).sum().item())
    total_norm = math.sqrt(sq_total)
    if total_norm > max_norm and math.isfinite(total_norm) and total_norm > 0.0:
        coef = max_norm / (total_norm + 1e-6)
        for grads in by_dev.values():
            torch._foreach_mul_(grads, coef)


def _apply_factorized_scale_bf16(
    s_init: torch.Tensor,
    d_row: torch.Tensor | None,
    d_col: torch.Tensor | None,
) -> torch.Tensor:
    if d_row is None or d_col is None:
        return s_init.to(torch.bfloat16).contiguous()
    m = (1.0 + d_row.float() + d_col.float()).clamp(0.5, 2.0)
    return (s_init.float() * m).to(torch.bfloat16).contiguous()


def _apply_full_scale_bf16(
    s_init: torch.Tensor,
    s_delta: torch.Tensor | None,
) -> torch.Tensor:
    if s_delta is None:
        return s_init.to(torch.bfloat16).contiguous()
    m = (1.0 + s_delta.float()).clamp(0.5, 2.0)
    return (s_init.float() * m).to(torch.bfloat16).contiguous()


class _GroupedMMW4FullScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        s_init: torch.Tensor,
        s_delta: torch.Tensor,
        offs: torch.Tensor,
        group_size: int,
        num_bits: int = 4,
    ) -> torch.Tensor:
        E, N, _Kp = packed.shape
        x_bf = x.to(torch.bfloat16).contiguous()
        m = (1.0 + s_delta.float()).clamp(0.5, 2.0)
        s_bf16 = (s_init.float() * m).to(torch.bfloat16)
        w = _dequant_experts_wn_3d_fast(packed, s_bf16, group_size, num_bits=num_bits)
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
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        s_init: torch.Tensor,
        d_row: torch.Tensor,
        d_col: torch.Tensor,
        offs: torch.Tensor,
        group_size: int,
        num_bits: int = 4,
    ) -> torch.Tensor:
        E, N, _Kp = packed.shape
        x_bf = x.to(torch.bfloat16).contiguous()
        m = (1.0 + d_row.float() + d_col.float()).clamp(0.5, 2.0)
        s_bf16 = (s_init.float() * m).to(torch.bfloat16)
        w = _dequant_experts_wn_3d_fast(packed, s_bf16, group_size, num_bits=num_bits)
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
        ctx.save_for_backward(x_bf, packed, s_init, d_row, d_col, offs)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf, packed, s_init, d_row, d_col, offs = ctx.saved_tensors
        group_size = ctx.group_size
        num_bits = ctx.num_bits
        E, N, Kp = packed.shape
        K = Kp * (32 // num_bits)
        G = K // group_size

        m_raw = 1.0 + d_row.float() + d_col.float()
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
        if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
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

        return grad_x, None, None, grad_d_row, grad_d_col, None, None, None


@torch.no_grad()
def _dequant_experts_w4_qat_3d(
    packed: torch.Tensor, scale: torch.Tensor, z_res: torch.Tensor, group_size: int
) -> torch.Tensor:
    E, N, Kp = packed.shape
    K = Kp * 8
    G = K // group_size
    scale_bf = scale.to(torch.bfloat16)
    w = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed.device)
    chunk_e = max(1, min(E, 32))
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        ce = e1 - e0
        q_i8 = _unpack_experts_wn_i8(packed[e0:e1], group_size, num_bits=4)
        dz = z_res[e0:e1].view(ce, N, G, group_size).round()
        q_eff = (q_i8.to(dz.dtype) + dz).clamp(-8.0, 7.0).to(torch.bfloat16)
        w[e0:e1].copy_((q_eff * scale_bf[e0:e1].unsqueeze(-1)).reshape(ce, N, K))
    return w


class _GroupedMMW4QAT(torch.autograd.Function):
    """End-to-end clamped-STE W4 QAT + trainable (factorized or full) expert scales."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        s_init: torch.Tensor,
        z_res: torch.Tensor,
        s_delta: torch.Tensor | None,
        d_row: torch.Tensor | None,
        d_col: torch.Tensor | None,
        offs: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        E, N, _Kp = packed.shape
        x_bf = x.to(torch.bfloat16).contiguous()
        if s_delta is not None:
            m = (1.0 + s_delta.float()).clamp(0.5, 2.0)
        elif d_row is not None and d_col is not None:
            m = (1.0 + d_row.float() + d_col.float()).clamp(0.5, 2.0)
        else:
            m = torch.ones_like(s_init, dtype=torch.float32)
        s_bf16 = (s_init.float() * m).to(torch.bfloat16)
        w = _dequant_experts_w4_qat_3d(packed, s_bf16, z_res, group_size)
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
        ctx.save_for_backward(x_bf, packed, s_init, z_res, s_delta, d_row, d_col, offs)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf, packed, s_init, z_res, s_delta, d_row, d_col, offs = ctx.saved_tensors
        group_size = ctx.group_size
        E, N, Kp = packed.shape
        K = Kp * 8
        G = K // group_size

        if s_delta is not None:
            m_raw = 1.0 + s_delta.float()
        elif d_row is not None and d_col is not None:
            m_raw = 1.0 + d_row.float() + d_col.float()
        else:
            m_raw = torch.ones_like(s_init, dtype=torch.float32)
        m = m_raw.clamp(0.5, 2.0)
        s_bf16 = (s_init.float() * m).to(torch.bfloat16)
        w = _dequant_experts_w4_qat_3d(packed, s_bf16, z_res, group_size)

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

        grad_z = None
        grad_s_delta = None
        grad_d_row = None
        grad_d_col = None
        need_scale = (s_delta is not None and ctx.needs_input_grad[4]) or (
            d_row is not None and (ctx.needs_input_grad[5] or ctx.needs_input_grad[6])
        )
        need_z = ctx.needs_input_grad[3]
        if need_scale or need_z:
            if _check_grouped_mm_2d2d(x_bf.device) and (E * N * K * 2 <= 4_000_000_000):
                dw = torch._grouped_mm(g_out.t(), x_bf, offs=offs)
                prev_offs = torch.cat([offs.new_zeros(1), offs[:-1]])
                empty = offs == prev_offs
                if empty.any():
                    dw[empty] = 0.0
            else:
                if offs_l is None:
                    offs_l = offs.tolist()
                dw = torch.zeros((E, N, K), dtype=torch.bfloat16, device=x_bf.device)
                prev = 0
                for e, end in enumerate(offs_l):
                    if end > prev:
                        dw[e] = torch.mm(g_out[prev:end].t(), x_bf[prev:end])
                    prev = end

            grad_m = torch.empty((E, N, G), dtype=torch.float32, device=x_bf.device) if need_scale else None
            if need_z:
                grad_z = torch.empty_like(z_res)
            chunk_e = max(1, min(E, 32))
            for e0 in range(0, E, chunk_e):
                e1 = min(E, e0 + chunk_e)
                ce = e1 - e0
                q0 = _unpack_experts_wn_i8(packed[e0:e1], group_size, num_bits=4).to(torch.float32)
                z_c = z_res[e0:e1].view(ce, N, G, group_size).float()
                dw_g = dw[e0:e1].view(ce, N, G, group_size).float()
                if grad_m is not None:
                    q_eff = (q0 + z_c.round()).clamp(-8.0, 7.0)
                    grad_m[e0:e1] = (dw_g * q_eff).sum(dim=-1) * s_init[e0:e1].float()
                if grad_z is not None:
                    q_cont = q0 + z_c
                    ste_ok = ((q_cont > -8.5) & (q_cont < 7.5)).float()
                    grad_z[e0:e1] = (
                        dw_g * s_bf16[e0:e1].float().unsqueeze(-1) * ste_ok
                    ).reshape(ce, N, K).to(z_res.dtype)
            del dw

            if grad_m is not None:
                clamp_mask = ((m_raw > 0.5) & (m_raw < 2.0)).float()
                grad_m.mul_(clamp_mask)
                if s_delta is not None and ctx.needs_input_grad[4]:
                    grad_s_delta = grad_m.to(s_delta.dtype)
                else:
                    if d_row is not None and ctx.needs_input_grad[5]:
                        grad_d_row = grad_m.sum(dim=2, keepdim=True)
                    if d_col is not None and ctx.needs_input_grad[6]:
                        grad_d_col = grad_m.sum(dim=1, keepdim=True)

        return grad_x, None, None, grad_z, grad_s_delta, grad_d_row, grad_d_col, None, None


class _GroupedMMW4PolishGrad(torch.autograd.Function):
    """Exact full-dataset ∂KL/∂W + diagonal input curvature E[x²] accumulator for post-KL integer polish."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        s_bf16: torch.Tensor,
        offs: torch.Tensor,
        e_sorted: torch.Tensor,
        counts: torch.Tensor,
        group_size: int,
        state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        _E, N, _Kp = packed.shape
        x_bf = x.to(torch.bfloat16).contiguous()
        w = _dequant_experts_wn_3d_fast(packed, s_bf16, group_size, num_bits=4)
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
        ctx.state = state
        ctx.save_for_backward(x_bf, packed, s_bf16, offs, e_sorted, counts)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf, packed, s_bf16, offs, e_sorted, counts = ctx.saved_tensors
        group_size = ctx.group_size
        state = ctx.state
        E, N, Kp = packed.shape
        K = Kp * 8

        w = _dequant_experts_wn_3d_fast(packed, s_bf16, group_size, num_bits=4)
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

        if _check_grouped_mm_2d2d(x_bf.device) and (E * N * K * 2 <= 4_000_000_000):
            dw = torch._grouped_mm(g_out.t(), x_bf, offs=offs)
            prev_offs = torch.cat([offs.new_zeros(1), offs[:-1]])
            empty = offs == prev_offs
            if empty.any():
                dw[empty] = 0
            state["g_acc"].add_(dw.float())
            del dw
        else:
            if offs_l is None:
                offs_l = offs.tolist()
            prev = 0
            for e, end in enumerate(offs_l):
                if end > prev:
                    state["g_acc"][e].addmm_(g_out[prev:end].float().t(), x_bf[prev:end].float())
                prev = end

        if e_sorted.numel() > 0:
            state["x2_sum"].index_add_(0, e_sorted, x_bf.float().square())
        state["tok_cnt"].add_(counts.to(torch.int64))
        return grad_x, None, None, None, None, None, None, None


class FrozenPackedExpertsW4(nn.Module):
    """Packed int32 W4/W8A16 routed experts with fused dequant + factorized/full scales + optional QAT z_res."""

    def __init__(
        self,
        num_experts: int,
        gu_packed: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_packed: torch.Tensor,
        dn_scale: torch.Tensor,
        group_size: int,
        trainable_scales: bool = False,
        num_bits: int = 4,
        scale_mode: str = "factorized",
        qat_z: bool = False,
    ) -> None:
        super().__init__()
        assert scale_mode in ("factorized", "full")
        self.num_experts = num_experts
        self.group_size = group_size
        self.num_bits = num_bits
        self.trainable_scales = trainable_scales
        self.scale_mode = scale_mode
        self.qat_z = bool(qat_z and num_bits == 4)
        self.register_buffer("gu_packed", gu_packed)
        self.register_buffer("gu_scale", gu_scale)
        self.register_buffer("dn_packed", dn_packed)
        self.register_buffer("dn_scale", dn_scale)
        self.gu_d_row = None
        self.gu_d_col = None
        self.dn_d_row = None
        self.dn_d_col = None
        self.gu_s_delta = None
        self.dn_s_delta = None
        self.gu_z_res = None
        self.dn_z_res = None
        self._polish_state: dict[str, dict[str, torch.Tensor]] | None = None
        self.packed_modified: bool = False
        if trainable_scales:
            dev = gu_scale.device
            if scale_mode == "full":
                self.gu_s_delta = nn.Parameter(torch.zeros(gu_scale.shape, dtype=torch.float32, device=dev))
                self.dn_s_delta = nn.Parameter(torch.zeros(dn_scale.shape, dtype=torch.float32, device=dev))
            else:
                E, N_gu, G_gu = gu_scale.shape
                _, N_dn, G_dn = dn_scale.shape
                self.gu_d_row = nn.Parameter(torch.zeros((E, N_gu, 1), dtype=torch.float32, device=dev))
                self.gu_d_col = nn.Parameter(torch.zeros((E, 1, G_gu), dtype=torch.float32, device=dev))
                self.dn_d_row = nn.Parameter(torch.zeros((E, N_dn, 1), dtype=torch.float32, device=dev))
                self.dn_d_col = nn.Parameter(torch.zeros((E, 1, G_dn), dtype=torch.float32, device=dev))
        if self.qat_z:
            dev = gu_packed.device
            self.gu_z_res = nn.Parameter(
                torch.zeros((gu_packed.shape[0], gu_packed.shape[1], gu_packed.shape[2] * 8), dtype=torch.float16, device=dev)
            )
            self.dn_z_res = nn.Parameter(
                torch.zeros((dn_packed.shape[0], dn_packed.shape[1], dn_packed.shape[2] * 8), dtype=torch.float16, device=dev)
            )

    @torch.no_grad()
    def current_scales_bf16(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scale_mode == "full":
            return (
                _apply_full_scale_bf16(self.gu_scale, self.gu_s_delta),
                _apply_full_scale_bf16(self.dn_scale, self.dn_s_delta),
            )
        return (
            _apply_factorized_scale_bf16(self.gu_scale, self.gu_d_row, self.gu_d_col),
            _apply_factorized_scale_bf16(self.dn_scale, self.dn_d_row, self.dn_d_col),
        )

    @torch.no_grad()
    def current_packed_int32(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.qat_z:
            return self.gu_packed, self.dn_packed

        def _repack(packed: torch.Tensor, z_res: torch.Tensor) -> torch.Tensor:
            E, N, Kp = packed.shape
            K = Kp * 8
            out = torch.empty((E, N, Kp), dtype=torch.int32, device="cpu")
            chunk_e = max(1, min(E, 32))
            for e0 in range(0, E, chunk_e):
                e1 = min(E, e0 + chunk_e)
                q0 = _unpack_experts_wn_i8(packed[e0:e1], self.group_size, num_bits=4).reshape(e1 - e0, N, K)
                q_eff = (q0.to(torch.float16) + z_res[e0:e1].round()).clamp(-8.0, 7.0).to(torch.int8)
                out[e0:e1] = pack_sym_int_to_int32(q_eff, 4).cpu()
            return out

        return _repack(self.gu_packed, self.gu_z_res), _repack(self.dn_packed, self.dn_z_res)

    def forward(self, x: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
        M, _H = x.shape
        K_top = top_idx.shape[1]
        E = self.num_experts
        flat_e = top_idx.reshape(-1)
        flat_w = top_w.reshape(-1)
        tok_all = torch.arange(M, device=x.device).unsqueeze(1).expand(M, K_top).reshape(-1)

        order = torch.argsort(flat_e, stable=False)
        e_sorted = flat_e[order]
        tok_sorted = tok_all[order]
        w_sorted = flat_w[order]

        x_sorted = x[tok_sorted]
        counts = torch.bincount(e_sorted, minlength=E)
        offs = counts.cumsum(0, dtype=torch.int32)

        if self._polish_state is not None and torch.is_grad_enabled():
            gu_s, dn_s = self.current_scales_bf16()
            gu_out = _GroupedMMW4PolishGrad.apply(
                x_sorted, self.gu_packed, gu_s, offs, e_sorted, counts, self.group_size, self._polish_state["gu"]
            )
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            out_sorted = _GroupedMMW4PolishGrad.apply(
                mid, self.dn_packed, dn_s, offs, e_sorted, counts, self.group_size, self._polish_state["dn"]
            )
        elif self.qat_z and torch.is_grad_enabled():
            gu_out = _GroupedMMW4QAT.apply(
                x_sorted,
                self.gu_packed,
                self.gu_scale,
                self.gu_z_res,
                self.gu_s_delta,
                self.gu_d_row,
                self.gu_d_col,
                offs,
                self.group_size,
            )
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            out_sorted = _GroupedMMW4QAT.apply(
                mid,
                self.dn_packed,
                self.dn_scale,
                self.dn_z_res,
                self.dn_s_delta,
                self.dn_d_row,
                self.dn_d_col,
                offs,
                self.group_size,
            )
        elif self.trainable_scales and torch.is_grad_enabled():
            if self.scale_mode == "full":
                gu_out = _GroupedMMW4FullScale.apply(
                    x_sorted, self.gu_packed, self.gu_scale, self.gu_s_delta, offs, self.group_size, self.num_bits
                )
                gate, up = gu_out.chunk(2, dim=-1)
                mid = F.silu(gate) * up
                out_sorted = _GroupedMMW4FullScale.apply(
                    mid, self.dn_packed, self.dn_scale, self.dn_s_delta, offs, self.group_size, self.num_bits
                )
            else:
                gu_out = _GroupedMMW4Scale.apply(
                    x_sorted, self.gu_packed, self.gu_scale, self.gu_d_row, self.gu_d_col, offs, self.group_size, self.num_bits
                )
                gate, up = gu_out.chunk(2, dim=-1)
                mid = F.silu(gate) * up
                out_sorted = _GroupedMMW4Scale.apply(
                    mid, self.dn_packed, self.dn_scale, self.dn_d_row, self.dn_d_col, offs, self.group_size, self.num_bits
                )
        else:
            gu_s, dn_s = self.current_scales_bf16()
            if _check_grouped_mm(x.device):
                w_gu = (
                    _dequant_experts_w4_qat_3d(self.gu_packed, gu_s, self.gu_z_res, self.group_size)
                    if self.qat_z
                    else _dequant_experts_wn_3d_fast(self.gu_packed, gu_s, self.group_size, num_bits=self.num_bits)
                )
                gu_out = _GroupedMMFrozenW.apply(x_sorted, w_gu, offs)
                del w_gu
                gate, up = gu_out.chunk(2, dim=-1)
                mid = F.silu(gate) * up
                w_dn = (
                    _dequant_experts_w4_qat_3d(self.dn_packed, dn_s, self.dn_z_res, self.group_size)
                    if self.qat_z
                    else _dequant_experts_wn_3d_fast(self.dn_packed, dn_s, self.group_size, num_bits=self.num_bits)
                )
                out_sorted = _GroupedMMFrozenW.apply(mid, w_dn, offs)
                del w_dn
            else:
                w_gu = (
                    _dequant_experts_w4_qat_3d(self.gu_packed, gu_s, self.gu_z_res, self.group_size)
                    if self.qat_z
                    else _dequant_experts_wn_3d_fast(self.gu_packed, gu_s, self.group_size, num_bits=self.num_bits)
                )
                w_dn = (
                    _dequant_experts_w4_qat_3d(self.dn_packed, dn_s, self.dn_z_res, self.group_size)
                    if self.qat_z
                    else _dequant_experts_wn_3d_fast(self.dn_packed, dn_s, self.group_size, num_bits=self.num_bits)
                )
                counts_list = counts.tolist()
                chunks = []
                pos = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    cur = x_sorted[pos : pos + cnt]
                    pos += cnt
                    gate, up = F.linear(cur, w_gu[e]).chunk(2, dim=-1)
                    chunks.append(F.linear(F.silu(gate) * up, w_dn[e]))
                del w_gu, w_dn
                out_sorted = torch.cat(chunks, dim=0) if chunks else x_sorted.new_empty((0, x.shape[-1]))

        out_sorted = out_sorted * w_sorted.unsqueeze(-1).to(out_sorted.dtype)
        out = torch.zeros_like(x)
        out.index_add_(0, tok_sorted, out_sorted.to(out.dtype))
        return out


# ---------------------------------------------------------------------------
# 4. Exact Pure-PyTorch Qwen4Exp primitives (bit-exact with strix-vllm)
# ---------------------------------------------------------------------------


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * (1.0 + w.float())).to(x.dtype)


def grouped_gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, groups: int, eps: float = 1e-6) -> torch.Tensor:
    orig = x.shape
    gdim = orig[-1] // groups
    xg = x.float().view(*orig[:-1], groups, gdim)
    rrms = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + eps)
    wg = w.float().view(groups, gdim)
    return (xg * rrms * (1.0 + wg)).view(orig).to(x.dtype)


def rms_norm_gated_sigmoid(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = xf * rrms * w.float() * torch.sigmoid(z.float())
    return y.to(x.dtype)


def hc_mix_fn(
    h: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inj: torch.Tensor | None,
    hc_count: int = 4,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    xn = grouped_gemma_rms_norm(h, hc_norm_w, groups=hc_count, eps=eps)
    low = F.silu(F.linear(xn, w_down.to(xn.dtype)).float() / hc_count).to(xn.dtype)
    gate = F.linear(low, w_up.to(low.dtype))
    block_in = (
        (torch.sigmoid(gate.float()) * xn.float())
        .view(*h.shape[:-1], hc_count, h.shape[-1] // hc_count)
        .mean(dim=-2)
        .to(h.dtype)
    )
    inj = F.linear(xn, w_inj.to(xn.dtype)) if w_inj is not None else None
    return block_in, inj


def hc_combine_fn(h: torch.Tensor, block_out: torch.Tensor, inj: torch.Tensor, hc_count: int = 4) -> torch.Tensor:
    hs = h.shape[-1] // hc_count
    scale = 2.0 * torch.sigmoid(inj.float() / hc_count)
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
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=q.device, dtype=torch.float32) / rotary_dim))
    freqs = torch.einsum("t,d->td", positions.to(device=q.device, dtype=torch.float32), inv_freq)[None, :, None, :]
    cos, sin = freqs.cos(), freqs.sin()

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
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K**-0.5
    pad = (-T) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    NC = q.shape[1] // chunk_size
    C = chunk_size
    q_c = q.float().transpose(1, 2).view(B, H, NC, C, K) * scale
    k_c = k.float().transpose(1, 2).view(B, H, NC, C, K)
    v_c = v.float().transpose(1, 2).view(B, H, NC, C, V)
    g_c = g.float().transpose(1, 2).view(B, H, NC, C)
    beta_c = beta.float().transpose(1, 2).view(B, H, NC, C)

    g_cum = g_c.cumsum(dim=-1)
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    decay_strict = torch.where(tril_strict, g_diff.clamp(-40.0, 40.0).exp(), torch.zeros_like(g_diff))
    decay_inc = torch.where(tril_inc, g_diff.clamp(-40.0, 40.0).exp(), torch.zeros_like(g_diff))

    kkt = torch.matmul(k_c, k_c.transpose(-1, -2))
    A = beta_c.unsqueeze(-1) * decay_strict * kkt
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    M_inv = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False, unitriangular=True)

    W = torch.matmul(M_inv, k_c * (beta_c * g_cum.clamp(-40.0, 40.0).exp()).unsqueeze(-1))
    U = torch.matmul(M_inv, v_c * beta_c.unsqueeze(-1))
    qkt = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_inc

    S = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
    outs = []
    for c in range(NC):
        wc, uc, qc, kc, gc = W[:, :, c], U[:, :, c], q_c[:, :, c], k_c[:, :, c], g_cum[:, :, c]
        g_end = gc[:, :, -1:]
        v_new = uc - torch.matmul(wc, S)
        o_inter = torch.matmul(qc * gc.clamp(-40.0, 40.0).exp().unsqueeze(-1), S)
        o_intra = torch.matmul(qkt[:, :, c], v_new)
        outs.append(o_inter + o_intra)
        k_decay = kc * (g_end - gc).clamp(-40.0, 40.0).exp().unsqueeze(-1)
        S = S * g_end.clamp(-40.0, 40.0).exp().unsqueeze(-1) + torch.matmul(k_decay.transpose(-1, -2), v_new)

    return torch.cat(outs, dim=2).transpose(1, 2)[:, :T].to(v.dtype)


def compute_ple_ngram_ids_cpu(
    input_ids: torch.Tensor,
    layer_multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    N, T = input_ids.shape
    ctx_len = int(layer_multipliers.numel()) - 1
    n_heads = ctx_len * heads_per_ngram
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
    return torch.remainder(mixed, sizes) + offsets


def lookup_ple_embeddings_and_amax(
    stream: HFShardStream,
    prefix: str,
    ngram_ids: torch.Tensor,
    split_ngram_parts: int = 128,
) -> tuple[torch.Tensor, float]:
    """Stream over all 128 BF16/FP8 PLE shards on CPU, gathering [N, T, H] BF16
    embeddings and tracking global max(abs(w)) for FP8 PLE export.
    """
    N, T, H_ng = ngram_ids.shape
    flat_ids = ngram_ids.reshape(-1)
    has_scale = stream.has(f"{prefix}.ple_embedding.ngram_embedding.weight_scale")
    scale = stream.get(f"{prefix}.ple_embedding.ngram_embedding.weight_scale").float().item() if has_scale else 1.0

    # Group PLE shard indices by safetensors file so each file is downloaded & read once!
    file_to_parts: dict[str, list[int]] = {}
    for s in range(split_ngram_parts):
        k = f"{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight"
        file_to_parts.setdefault(stream.weight_map[k], []).append(s)

    # Read shard_0 first to get shard_rows & head_dim
    s0_key = f"{prefix}.ple_embedding.ngram_embedding.shard_0.weight"
    s0 = stream.get(s0_key)
    shard_rows, head_dim = int(s0.shape[0]), int(s0.shape[1])
    del s0

    out = torch.empty((flat_ids.numel(), head_dim), dtype=torch.bfloat16)
    global_amax = 0.0
    for sf_name, parts in sorted(file_to_parts.items()):
        for s in parts:
            k = f"{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight"
            w = stream.get(k)
            w_amax = float(w.float().abs().max().item()) * scale
            if w_amax > global_amax:
                global_amax = w_amax
            lo = s * shard_rows
            hi = lo + shard_rows
            mask = (flat_ids >= lo) & (flat_ids < hi)
            if mask.any():
                local_idx = flat_ids[mask] - lo
                gathered = w[local_idx].float() * scale
                out[mask] = gathered.to(torch.bfloat16)
            del w
        # Only evict if this shard holds solely PLE keys (avoids re-downloading layer shards)
        non_ple = [k for k in stream.shard_to_keys.get(sf_name, []) if "ngram_embedding" not in k]
        if not non_ple:
            stream.evict_shard(sf_name)

    return out.view(N, T, H_ng * head_dim), global_amax


def apply_ple_layer_tensors(
    h: torch.Tensor,
    ple_emb: torch.Tensor,
    ple_t: dict[str, torch.Tensor],
    eps: float = 1e-6,
    hc_count: int = 4,
    dilation: int = 3,
) -> torch.Tensor:
    B, T, HC_H = h.shape
    H = HC_H // hc_count
    key = F.linear(ple_emb, ple_t["key_proj"])
    val = F.linear(ple_emb, ple_t["value_proj"])
    k_n = grouped_gemma_rms_norm(key, ple_t["norm_key"], groups=hc_count, eps=eps).view(B, T, hc_count, H)
    q_n = grouped_gemma_rms_norm(h, ple_t["norm_query"], groups=hc_count, eps=eps).view(B, T, hc_count, H)
    dot = (k_n.float() * q_n.float()).sum(dim=-1) / math.sqrt(H)
    g = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp_min(1e-6))).to(h.dtype)
    gated = (g.unsqueeze(-1) * val.unsqueeze(-2)).view(B, T, HC_H)
    conv_in = grouped_gemma_rms_norm(gated, ple_t["norm_conv"], groups=hc_count, eps=eps)
    w_conv = ple_t["conv1d"]
    pad = (w_conv.shape[-1] - 1) * dilation
    conv_out = F.conv1d(F.pad(conv_in.transpose(1, 2), (pad, 0)), w_conv, groups=HC_H, dilation=dilation).transpose(1, 2)
    conv_out = F.silu(conv_out.float()).to(h.dtype)
    return h + gated + conv_out


# ---------------------------------------------------------------------------
# 5. Differentiable Qwen4Exp Layer Module (used in Stage 1 GSQ & Stage 3 KL-QAD)
# ---------------------------------------------------------------------------


class Qwen4LayerModule(nn.Module):
    """Exact Qwen4Exp decoder layer supporting BF16, GSQLinearW4, or FrozenScaleCTLinear
    dense projections and either BF16 or FrozenPackedExpertsW4 routed experts.
    """

    def __init__(self, l_idx: int, cfg: dict, ltype: str, ple_t: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.l_idx = l_idx
        self.ltype = ltype
        self.hc_count = int(cfg["hc_count"])
        self.eps = float(cfg["rms_norm_eps"])
        self.top_k = int(cfg["num_experts_per_tok"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rotary_dim = int(self.head_dim * float(cfg["partial_rotary_factor"]))
        self.rope_theta = float(cfg["rope_parameters"]["rope_theta"])
        self.num_k_heads = int(cfg["linear_num_key_heads"])
        self.num_v_heads = int(cfg["linear_num_value_heads"])
        self.head_k_dim = int(cfg["linear_key_head_dim"])
        self.head_v_dim = int(cfg["linear_value_head_dim"])

        self.has_ple = ple_t is not None
        if ple_t is not None:
            for k, v in ple_t.items():
                self.register_buffer(f"ple_{k}", v)

        # HyperConnection buffers / trainable norms
        self.ah_norm = nn.Parameter(torch.empty(0), requires_grad=False)
        self.mh_norm = nn.Parameter(torch.empty(0), requires_grad=False)
        self.register_buffer("ah_down", torch.empty(0))
        self.register_buffer("ah_up", torch.empty(0))
        self.register_buffer("ah_inj", torch.empty(0))
        self.register_buffer("mh_down", torch.empty(0))
        self.register_buffer("mh_up", torch.empty(0))
        self.register_buffer("mh_inj", torch.empty(0))

        # Dense projections map (attr names match FUSED_UNITS paths with '.' -> '__')
        self.projs = nn.ModuleDict()
        # Non-quantized attention/MoE params
        self.register_buffer("w_router", torch.empty(0))
        self.register_buffer("w_sgate", torch.empty(0))
        if ltype == "linear_attention":
            self.register_buffer("w_a", torch.empty(0))
            self.register_buffer("w_b", torch.empty(0))
            self.register_buffer("w_conv", torch.empty(0))
            self.register_buffer("a_log", torch.empty(0))
            self.register_buffer("dt_bias", torch.empty(0))
            self.gdn_norm = nn.Parameter(torch.empty(0), requires_grad=False)
        else:
            self.q_norm = nn.Parameter(torch.empty(0), requires_grad=False)
            self.k_norm = nn.Parameter(torch.empty(0), requires_grad=False)

        self.experts_mod: nn.Module | None = None
        self.bf16_gu: torch.Tensor | None = None
        self.bf16_dn: torch.Tensor | None = None

    @staticmethod
    def _pname(p: str) -> str:
        return p.replace(".", "__")

    def set_proj(self, p: str, mod: nn.Module) -> None:
        self.projs[self._pname(p)] = mod

    def get_proj(self, p: str) -> nn.Module:
        return self.projs[self._pname(p)]

    def load_fixed_from_stream(self, stream: HFShardStream, dev: torch.device) -> None:
        lp = f"model.language_model.layers.{self.l_idx}"
        self.ah_norm = nn.Parameter(stream.get_bf16(f"{lp}.attn_hyper_connection.hc_norm.weight", dev), requires_grad=False)
        self.ah_down = stream.get_bf16(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight", dev)
        self.ah_up = stream.get_bf16(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight", dev)
        self.ah_inj = stream.get_bf16(f"{lp}.attn_hyper_connection.block_inject_weight.weight", dev)
        self.mh_norm = nn.Parameter(stream.get_bf16(f"{lp}.mlp_hyper_connection.hc_norm.weight", dev), requires_grad=False)
        self.mh_down = stream.get_bf16(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight", dev)
        self.mh_up = stream.get_bf16(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight", dev)
        self.mh_inj = stream.get_bf16(f"{lp}.mlp_hyper_connection.block_inject_weight.weight", dev)

        self.w_router = stream.get_bf16(f"{lp}.mlp.gate.weight", dev)
        self.w_sgate = stream.get_bf16(f"{lp}.mlp.shared_expert_gate.weight", dev)

        if self.ltype == "linear_attention":
            ap = f"{lp}.linear_attn"
            self.w_a = stream.get_bf16(f"{ap}.in_proj_a.weight", dev)
            self.w_b = stream.get_bf16(f"{ap}.in_proj_b.weight", dev)
            self.w_conv = stream.get_bf16(f"{ap}.conv1d.weight", dev)
            self.a_log = stream.get(f"{ap}.A_log", dev).float()
            self.dt_bias = stream.get(f"{ap}.dt_bias", dev).float()
            self.gdn_norm = nn.Parameter(stream.get_bf16(f"{ap}.norm.weight", dev), requires_grad=False)
        else:
            ap = f"{lp}.self_attn"
            self.q_norm = nn.Parameter(stream.get_bf16(f"{ap}.q_norm.weight", dev), requires_grad=False)
            self.k_norm = nn.Parameter(stream.get_bf16(f"{ap}.k_norm.weight", dev), requires_grad=False)

    def _ple_dict(self) -> dict[str, torch.Tensor]:
        return {
            "key_proj": self.ple_key_proj,
            "value_proj": self.ple_value_proj,
            "norm_key": self.ple_norm_key,
            "norm_query": self.ple_norm_query,
            "norm_conv": self.ple_norm_conv,
            "conv1d": self.ple_conv1d,
        }

    def forward(
        self,
        h: torch.Tensor,
        positions: torch.Tensor,
        ple_emb: torch.Tensor | None = None,
        hessian_accum: tuple[list[torch.Tensor], list[torch.Tensor], list[int]] | None = None,
        capture_x_mlp: list[torch.Tensor] | None = None,
        qep_ref: tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        if self.has_ple and ple_emb is not None:
            h = apply_ple_layer_tensors(h, ple_emb, self._ple_dict(), eps=self.eps, hc_count=self.hc_count)

        x_attn, inj_attn = hc_mix_fn(h, self.ah_norm, self.ah_down, self.ah_up, self.ah_inj, self.hc_count, self.eps)
        if self.ltype == "linear_attention":
            qkv = self.get_proj("linear_attn.in_proj_qkv")(x_attn)
            z = self.get_proj("linear_attn.in_proj_z")(x_attn).view(B, T, self.num_v_heads, self.head_v_dim)
            a = F.linear(x_attn, self.w_a).float()
            b = F.linear(x_attn, self.w_b).float()
            k_sz = self.w_conv.shape[-1]
            qkv_c = F.silu(
                F.conv1d(F.pad(qkv.transpose(1, 2), (k_sz - 1, 0)), self.w_conv, groups=qkv.shape[-1]).transpose(1, 2)
            )
            kd = self.num_k_heads * self.head_k_dim
            vd = self.num_v_heads * self.head_v_dim
            q, k, v = qkv_c.split([kd, kd, vd], dim=-1)
            q = F.normalize(q.view(B, T, self.num_k_heads, self.head_k_dim).float(), p=2, dim=-1, eps=1e-6).to(x_attn.dtype)
            k = F.normalize(k.view(B, T, self.num_k_heads, self.head_k_dim).float(), p=2, dim=-1, eps=1e-6).to(x_attn.dtype)
            v = v.view(B, T, self.num_v_heads, self.head_v_dim)
            rep = self.num_v_heads // self.num_k_heads
            if rep > 1:
                q = q.repeat_interleave(rep, dim=2)
                k = k.repeat_interleave(rep, dim=2)
            g = -self.a_log.exp() * F.softplus(a + self.dt_bias)
            beta = torch.sigmoid(b)
            y = chunk_gated_delta_rule(q, k, v, g, beta)
            y = rms_norm_gated_sigmoid(y, z, self.gdn_norm, eps=self.eps).reshape(B, T, vd)
            attn_out = self.get_proj("linear_attn.out_proj")(y)
        else:
            q_gate = self.get_proj("self_attn.q_proj")(x_attn).view(B, T, self.n_heads, 2 * self.head_dim)
            q, gate = q_gate.chunk(2, dim=-1)
            k = self.get_proj("self_attn.k_proj")(x_attn).view(B, T, self.n_kv_heads, self.head_dim)
            v = self.get_proj("self_attn.v_proj")(x_attn).view(B, T, self.n_kv_heads, self.head_dim)
            q = gemma_rms_norm(q, self.q_norm, eps=self.eps)
            k = gemma_rms_norm(k, self.k_norm, eps=self.eps)
            q, k = apply_partial_neox_rope(q, k, positions, rotary_dim=self.rotary_dim, theta=self.rope_theta)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
            ).transpose(1, 2)
            y = (y * torch.sigmoid(gate.float()).to(y.dtype)).reshape(B, T, self.n_heads * self.head_dim)
            attn_out = self.get_proj("self_attn.o_proj")(y)

        h = hc_combine_fn(h, attn_out, inj_attn, hc_count=self.hc_count)
        x_mlp, inj_mlp = hc_mix_fn(h, self.mh_norm, self.mh_down, self.mh_up, self.mh_inj, self.hc_count, self.eps)

        # MoE
        xf = x_mlp.reshape(-1, x_mlp.shape[-1])
        if capture_x_mlp is not None:
            capture_x_mlp.append(xf.detach())
        probs = F.softmax(F.linear(xf, self.w_router.to(xf.dtype)).float(), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        if self.experts_mod is not None:
            routed_out = self.experts_mod(xf, top_idx, top_w)
        else:
            # BF16 routed experts (with optional per-expert Hessian capture for Act-Order GPTQ)
            assert self.bf16_gu is not None and self.bf16_dn is not None
            E = int(self.bf16_gu.shape[0])
            flat_e = top_idx.reshape(-1)
            flat_w = top_w.reshape(-1)
            tok_all = torch.arange(xf.shape[0], device=xf.device).repeat_interleave(self.top_k)
            order = torch.argsort(flat_e, stable=False)
            e_sorted, tok_sorted, w_sorted = flat_e[order], tok_all[order], flat_w[order]
            counts = torch.bincount(e_sorted, minlength=E)
            x_sorted = xf[tok_sorted]

            if hessian_accum is not None:
                H_gu, H_dn, exp_cnt = hessian_accum
                counts_list = counts.tolist()
                out_chunks = []
                pos = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    xe = x_sorted[pos : pos + cnt]
                    tok_e = tok_sorted[pos : pos + cnt] if qep_ref is not None else None
                    pos += cnt
                    xef = xe.float()
                    H_gu[e].addmm_(xef.t(), xef)
                    gate_e, up_e = F.linear(xe, self.bf16_gu[e]).chunk(2, dim=-1)
                    mid_e = F.silu(gate_e) * up_e
                    mid_f = mid_e.float()
                    H_dn[e].addmm_(mid_f.t(), mid_f)
                    if qep_ref is not None:
                        x_mlp_ref, C_gu, C_dn = qep_ref
                        xe_ref = x_mlp_ref[tok_e]
                        delta_e = (xe_ref - xe).float()
                        C_gu[e].addmm_(delta_e.t(), xef)
                        gate_r, up_r = F.linear(xe_ref, self.bf16_gu[e]).chunk(2, dim=-1)
                        mid_r = F.silu(gate_r) * up_r
                        delta_m = (mid_r - mid_e).float()
                        C_dn[e].addmm_(delta_m.t(), mid_f)
                    exp_cnt[e] += cnt
                    out_chunks.append(F.linear(mid_e, self.bf16_dn[e]))
                out_sorted = torch.cat(out_chunks, dim=0)
            elif _check_grouped_mm(xf.device):
                offs = counts.cumsum(0, dtype=torch.int32)
                gu_out = _GroupedMMFrozenW.apply(x_sorted, self.bf16_gu, offs)
                g_p, u_p = gu_out.chunk(2, dim=-1)
                out_sorted = _GroupedMMFrozenW.apply(F.silu(g_p) * u_p, self.bf16_dn, offs)
            else:
                counts_list = counts.tolist()
                out_chunks = []
                pos = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    xe = x_sorted[pos : pos + cnt]
                    pos += cnt
                    g_p, u_p = F.linear(xe, self.bf16_gu[e]).chunk(2, dim=-1)
                    out_chunks.append(F.linear(F.silu(g_p) * u_p, self.bf16_dn[e]))
                out_sorted = torch.cat(out_chunks, dim=0)

            routed_out = torch.zeros_like(xf)
            routed_out.index_add_(0, tok_sorted, (out_sorted * w_sorted.unsqueeze(-1).to(out_sorted.dtype)).to(xf.dtype))

        sh_act = F.silu(self.get_proj("mlp.shared_expert.gate_proj")(xf)) * self.get_proj("mlp.shared_expert.up_proj")(xf)
        sh_out = self.get_proj("mlp.shared_expert.down_proj")(sh_act)
        sh_gate = torch.sigmoid(F.linear(xf, self.w_sgate.to(xf.dtype)).float()).to(xf.dtype)
        mlp_out = (routed_out + sh_out * sh_gate).view_as(x_mlp)
        return hc_combine_fn(h, mlp_out, inj_mlp, hc_count=self.hc_count)


class _BF16Linear(nn.Module):
    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


# ---------------------------------------------------------------------------
# 6. Diverse calibration corpus
# ---------------------------------------------------------------------------


def build_corpus(tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 248044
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


def _layer_projs(ltype: str) -> list[str]:
    if ltype == "linear_attention":
        return [
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ]
    return [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ]


def _load_ple_tensors(stream: HFShardStream, l_idx: int, dev: torch.device) -> dict[str, torch.Tensor]:
    pp = f"model.language_model.layers.{l_idx}.ple"
    return {
        "key_proj": stream.get_bf16(f"{pp}.key_proj.weight", dev),
        "value_proj": stream.get_bf16(f"{pp}.value_proj.weight", dev),
        "norm_key": stream.get_bf16(f"{pp}.norm_key.weight", dev),
        "norm_query": stream.get_bf16(f"{pp}.norm_query.weight", dev),
        "norm_conv": stream.get_bf16(f"{pp}.norm_conv.weight", dev),
        "conv1d": stream.get_bf16(f"{pp}.conv1d.weight", dev),
    }


def _load_bf16_layer(stream: HFShardStream, l_idx: int, cfg: dict, dev: torch.device) -> Qwen4LayerModule:
    ltype = cfg["layer_types"][l_idx]
    ple_t = _load_ple_tensors(stream, l_idx, dev) if (l_idx + 1) in set(cfg["ple_layer_ids"]) else None
    mod = Qwen4LayerModule(l_idx, cfg, ltype, ple_t=ple_t).to(dev)
    mod.load_fixed_from_stream(stream, dev)
    lp = f"model.language_model.layers.{l_idx}"
    for p in _layer_projs(ltype):
        mod.set_proj(p, _BF16Linear(stream.get_bf16(f"{lp}.{p}.weight", dev)))
    mod.bf16_gu = stream.get_bf16(f"{lp}.mlp.experts.gate_up_proj", dev)
    mod.bf16_dn = stream.get_bf16(f"{lp}.mlp.experts.down_proj", dev)
    return mod


# ---------------------------------------------------------------------------
# 7. Pre-compute PLE cache once (shared by sanity, Stage 1, and Stage 3!)
# ---------------------------------------------------------------------------


def ensure_corpus_and_ple(
    stream: HFShardStream,
    cfg: dict,
    work_dir: Path,
    tokenizer,
    n_total: int,
    seq_len: int,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], float]:
    ple_pt = work_dir / f"corpus_ple_{n_total}_{seq_len}.pt"
    if ple_pt.exists():
        _log(f"reusing cached corpus + PLE embeddings {ple_pt}")
        d = torch.load(ple_pt, map_location="cpu", weights_only=True)
        return d["seqs"], d["ple_embs"], float(d["ple_amax"])

    seqs = build_corpus(tokenizer, n_total, seq_len)
    inp_ids = seqs[:, :seq_len]
    eos_id = int(cfg["eos_token_id"])
    n_layers = int(cfg["num_hidden_layers"])
    ple_ids = set(cfg["ple_layer_ids"])
    split_parts = int(cfg["split_ngram_parts"])

    ple_embs: dict[int, torch.Tensor] = {}
    ple_amax = 0.0
    for l in range(n_layers):
        if (l + 1) in ple_ids:
            t0 = time.time()
            pp = f"model.language_model.layers.{l}.ple"
            mult = stream.get(f"{pp}.ple_embedding.layer_multipliers")
            vsizes = stream.get(f"{pp}.ple_embedding.ngram_heads_vocab_sizes")
            offs = stream.get(f"{pp}.ple_embedding.ngram_heads_offsets")
            ng_ids = compute_ple_ngram_ids_cpu(inp_ids, mult, vsizes, offs, eos_id)
            emb, amax = lookup_ple_embeddings_and_amax(stream, pp, ng_ids, split_ngram_parts=split_parts)
            ple_embs[l] = emb
            ple_amax = max(ple_amax, amax)
            _log(f"layer {l} PLE lookup done in {time.time() - t0:.1f}s ({tuple(emb.shape)}, global_amax={amax:.4f})")

    torch.save({"seqs": seqs, "ple_embs": ple_embs, "ple_amax": ple_amax}, ple_pt)
    return seqs, ple_embs, ple_amax


# ---------------------------------------------------------------------------
# 8. Stage 1: Layer-by-layer BF16 teacher + Act-Order GPTQ + GSQ + RCO
# ---------------------------------------------------------------------------


def run_stage1_and_teacher(
    stream: HFShardStream,
    cfg: dict,
    work_dir: Path,
    seqs: torch.Tensor,
    ple_embs: dict[int, torch.Tensor],
    n_calib: int,
    kl_n_seqs: int,
    batch_size: int,
    gsq_steps: int,
    gsq_lr: float,
    w4_group_size: int,
    expert_group_size: int,
    w8_group_size: int,
    w8_budget_frac: float = 1.0,
    intra_actorder: bool = False,
    cd_passes: int = 0,
    swiglu_w_balance: bool = False,
    qep_alpha: float = 0.0,
    student_hessian: bool = False,
    teacher_dir: Path | None = None,
) -> tuple[list[dict], list[dict], Path]:
    """Single streaming pass through all layers that BOTH:
      1) runs Stage-1 Act-Order GPTQ + GSQ + RCO on the first `n_calib` sequences, AND
      2) propagates all `n_total = kl_n_seqs + 16` teacher hidden states and writes
         `teacher_top64_{kl_n_seqs}.pt` at the end!

    Doing both in ONE streaming pass cuts Hugging Face downloads in HALF for
    335 GB `Qwen/Qwen3.8-Flash-Next`!
    """
    n_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    hc_count = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    n_experts = int(cfg["num_experts"])
    n_val = 16
    n_total = kl_n_seqs + n_val
    teacher_pt = (teacher_dir or work_dir) / f"teacher_top64_{kl_n_seqs}.pt"

    all_blocks_ok = all(
        (work_dir / f"block_{l:02d}.safetensors").exists() and (work_dir / f"block_{l:02d}.json").exists()
        for l in range(n_layers)
    )
    if all_blocks_ok and teacher_pt.exists():
        sens_records: list[dict] = []
        moe_records: list[dict] = []
        for l in range(n_layers):
            rec = json.loads((work_dir / f"block_{l:02d}.json").read_text())
            sens_records.extend(rec["sens"])
            if "moe_w4_rel_mse" in rec:
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": float(rec.get("moe_w4_mse", rec["moe_w4_rel_mse"])),
                        "moe_w4_rel_mse": float(rec["moe_w4_rel_mse"]),
                    }
                )
        _log(f"reusing all {n_layers} cached Stage-1 blocks + teacher logits {teacher_pt}")
        return sens_records, moe_records, teacher_pt

    dev = torch.device("cuda")
    use_student_prop = bool(student_hessian or qep_alpha > 0.0)
    need_teacher = not teacher_pt.exists()
    inp_ids = seqs[:n_total, :-1].long()
    N, T = inp_ids.shape
    n_run = N if need_teacher else min(N, max(kl_n_seqs, n_calib))
    positions = torch.arange(T, device=dev, dtype=torch.long)

    embed_w = stream.get_bf16("model.language_model.embed_tokens.weight", dev)
    hidden_cpu = torch.empty((n_run, T, hc_count * H), dtype=torch.bfloat16)
    with torch.no_grad():
        for b0 in range(0, n_run, batch_size):
            b1 = min(n_run, b0 + batch_size)
            e = F.embedding(inp_ids[b0:b1].to(dev), embed_w)
            hidden_cpu[b0:b1] = e.repeat(1, 1, hc_count).cpu()
    del embed_w
    student_cpu = hidden_cpu[:kl_n_seqs].clone() if use_student_prop else None
    torch.cuda.empty_cache()

    sens_records = []
    moe_records: list[dict] = []
    t_all = time.time()
    prefetch_ex = ThreadPoolExecutor(max_workers=1)
    prefetch_fut: Future | None = None

    for l in range(n_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        meta_file = work_dir / f"block_{l:02d}.json"
        need_quant = not (blk_file.exists() and meta_file.exists())
        ltype = cfg["layer_types"][l]
        projs = _layer_projs(ltype)
        t0 = time.time()

        if prefetch_fut is not None:
            prefetch_fut.result()
            prefetch_fut = None

        layer = _load_bf16_layer(stream, l, cfg, dev)

        # Overlap layer l+1 shard downloads with GPU compute on layer l
        if l + 1 < n_layers:
            prefetch_fut = prefetch_ex.submit(stream.prefetch_prefix, f"model.language_model.layers.{l + 1}.")

        # Accumulate per-expert Hessians across ALL kl_n_seqs
        H_gu = [torch.zeros((H, H), dtype=torch.float32, device=dev) for _ in range(n_experts)] if need_quant else None
        I_dim = int(cfg["moe_intermediate_size"])
        H_dn = [torch.zeros((I_dim, I_dim), dtype=torch.float32, device=dev) for _ in range(n_experts)] if need_quant else None
        use_qep_here = bool(need_quant and qep_alpha > 0.0 and l > 0)
        C_gu = [torch.zeros((H, H), dtype=torch.float32, device=dev) for _ in range(n_experts)] if use_qep_here else None
        C_dn = [torch.zeros((I_dim, I_dim), dtype=torch.float32, device=dev) for _ in range(n_experts)] if use_qep_here else None
        exp_cnt = [0] * n_experts if need_quant else None

        n_eval_keep = min(n_run, max(n_calib, batch_size)) if w8_budget_frac < 1.0 else min(n_run, min(batch_size, n_calib))
        prev_hidden_eval = hidden_cpu[:n_eval_keep].clone() if need_quant else None

        with torch.no_grad():
            for b0 in range(0, n_run, batch_size):
                b1 = min(n_run, b0 + batch_size)
                ple_b = ple_embs[l][b0:b1].to(dev) if l in ple_embs else None
                if use_student_prop and l > 0 and need_quant and b0 < kl_n_seqs:
                    x_ref_cap: list[torch.Tensor] = []
                    ob = layer(
                        hidden_cpu[b0:b1].to(dev),
                        positions,
                        ple_emb=ple_b,
                        capture_x_mlp=x_ref_cap if use_qep_here else None,
                    )
                    hidden_cpu[b0:b1] = ob.cpu()
                    del ob
                    qep_arg = (x_ref_cap[0], C_gu, C_dn) if use_qep_here else None
                    _ = layer(
                        student_cpu[b0:b1].to(dev),
                        positions,
                        ple_emb=ple_b,
                        hessian_accum=(H_gu, H_dn, exp_cnt),
                        qep_ref=qep_arg,
                    )
                    del x_ref_cap, _
                else:
                    h_acc = (H_gu, H_dn, exp_cnt) if (need_quant and b0 < kl_n_seqs) else None
                    ob = layer(hidden_cpu[b0:b1].to(dev), positions, ple_emb=ple_b, hessian_accum=h_acc)
                    hidden_cpu[b0:b1] = ob.cpu()
                    del ob

        if not need_quant:
            rec = json.loads(meta_file.read_text())
            sens_records.extend(rec["sens"])
            if "moe_w4_rel_mse" in rec:
                moe_records.append(
                    {
                        "layer": l,
                        "moe_w4_mse": float(rec.get("moe_w4_mse", rec["moe_w4_rel_mse"])),
                        "moe_w4_rel_mse": float(rec["moe_w4_rel_mse"]),
                    }
                )
            if use_student_prop and student_cpu is not None and l + 1 < n_layers:
                bt = load_file(str(blk_file), device="cpu")
                layer.bf16_gu = None
                layer.bf16_dn = None
                layer.experts_mod = FrozenPackedExpertsW4(
                    num_experts=n_experts,
                    gu_packed=bt["experts.gu_packed"].to(dev),
                    gu_scale=bt["experts.gu_scale"].to(dev),
                    dn_packed=bt["experts.dn_packed"].to(dev),
                    dn_scale=bt["experts.dn_scale"].to(dev),
                    group_size=expert_group_size,
                )
                with torch.no_grad():
                    for p in projs:
                        if f"{p}.w8_packed" in bt and w8_budget_frac >= 1.0:
                            q_d = unpack_int32_to_sym_int(bt[f"{p}.w8_packed"].to(dev), 8)
                            layer.set_proj(p, _BF16Linear(dequant_sym(q_d, bt[f"{p}.w8_scale"].to(dev), w8_group_size)))
                        elif f"{p}.w4_packed" in bt:
                            q_d = unpack_int32_to_sym_int(bt[f"{p}.w4_packed"].to(dev), 4)
                            layer.set_proj(p, _BF16Linear(dequant_sym(q_d, bt[f"{p}.w4_scale"].to(dev), w4_group_size)))
                    for b0 in range(0, kl_n_seqs, batch_size):
                        b1 = min(kl_n_seqs, b0 + batch_size)
                        ple_b = ple_embs[l][b0:b1].to(dev) if l in ple_embs else None
                        student_cpu[b0:b1] = layer(student_cpu[b0:b1].to(dev), positions, ple_emb=ple_b).cpu()
                del bt
            del layer
            torch.cuda.empty_cache()
            _log(f"layer {l:02d}/{n_layers} teacher forward only (reused Stage-1 block) [{time.time() - t0:.1f}s]")
            continue

        target_eval_cpu = hidden_cpu[:n_eval_keep]
        save_tensors: dict[str, torch.Tensor] = {}

        # A. Empirical Bayes Shrinkage Static-Group Dynamic H-Scale GPTQ W4A16 + SwiGLU Smoothing (+ optional QEP)
        t_exp = time.time()
        total_cnt = sum(exp_cnt)
        H_bar_gu = None
        v_bar_dn = 1.0
        eye_dn = None
        lam_gu = 0.5 * float(H)
        lam_dn = 0.25 * float(I_dim)
        if total_cnt > 0:
            # Per-channel SwiGLU up/down diagonal folding (zero runtime overhead, stock-vLLM compatible)
            cnt_t = torch.tensor(exp_cnt, dtype=torch.float32, device=dev)
            act_rms = torch.stack(
                [torch.diag(H_dn[ei]).clamp_min(0.0).div(max(exp_cnt[ei], 1)).sqrt() for ei in range(n_experts)],
                dim=0,
            )
            smooth_s, _ = _search_swiglu_smooth(
                layer.bf16_dn, act_rms, cnt_t, group_size=expert_group_size, w_balance=swiglu_w_balance
            )
            for ei in range(n_experts):
                if exp_cnt[ei] > 0:
                    s_e = smooth_s[ei]
                    inv_s = 1.0 / s_e
                    layer.bf16_gu[ei, I_dim:, :].copy_(
                        (layer.bf16_gu[ei, I_dim:, :].float() * inv_s.unsqueeze(1)).to(torch.bfloat16)
                    )
                    layer.bf16_dn[ei].copy_(
                        (layer.bf16_dn[ei].float() * s_e.unsqueeze(0)).to(torch.bfloat16)
                    )
                    H_dn[ei].mul_(inv_s.unsqueeze(1)).mul_(inv_s.unsqueeze(0))
                    if C_dn is not None:
                        C_dn[ei].mul_(inv_s.unsqueeze(1)).mul_(inv_s.unsqueeze(0))
            del cnt_t, act_rms, smooth_s

            H_sum_gu = torch.zeros((H, H), dtype=torch.float32, device=dev)
            dn_diag_sum = 0.0
            for ei in range(n_experts):
                if exp_cnt[ei] > 0:
                    H_sum_gu.add_(H_gu[ei])
                    dn_diag_sum += float(torch.diag(H_dn[ei]).sum().item())
            H_bar_gu = H_sum_gu / float(total_cnt)
            v_bar_dn = max(dn_diag_sum / float(total_cnt * I_dim), 1e-8)
            eye_dn = torch.eye(I_dim, dtype=torch.float32, device=dev)
            del H_sum_gu

        gu_p_list, gu_s_list, dn_p_list, dn_s_list = [], [], [], []
        qep_gu_rels, qep_dn_rels = [], []
        gptq_chunk = 64
        for e0 in range(0, n_experts, gptq_chunk):
            e1 = min(n_experts, e0 + gptq_chunk)
            if H_bar_gu is not None:
                hg_b = torch.stack(
                    [H_gu[ei].add_(H_bar_gu, alpha=lam_gu).div_(float(exp_cnt[ei]) + lam_gu) for ei in range(e0, e1)],
                    dim=0,
                )
                hd_b = torch.stack(
                    [H_dn[ei].add_(eye_dn, alpha=lam_dn * v_bar_dn).div_(float(exp_cnt[ei]) + lam_dn) for ei in range(e0, e1)],
                    dim=0,
                )
            else:
                hg_b, hd_b = None, None
            for ei in range(e0, e1):
                H_gu[ei] = None
                H_dn[ei] = None
            damp_gu = torch.tensor(
                [0.01 if exp_cnt[ei] >= H else 0.05 for ei in range(e0, e1)], dtype=torch.float32, device=dev
            ).unsqueeze(1)
            damp_dn = torch.tensor(
                [0.01 if exp_cnt[ei] >= I_dim else 0.05 for ei in range(e0, e1)], dtype=torch.float32, device=dev
            ).unsqueeze(1)
            w_gu_in = layer.bf16_gu[e0:e1]
            w_dn_in = layer.bf16_dn[e0:e1]
            if use_qep_here and hg_b is not None and C_gu is not None and C_dn is not None:
                cg_b = torch.stack(
                    [C_gu[ei].div_(float(exp_cnt[ei]) + lam_gu) for ei in range(e0, e1)],
                    dim=0,
                )
                cd_b = torch.stack(
                    [C_dn[ei].div_(float(exp_cnt[ei]) + lam_dn) for ei in range(e0, e1)],
                    dim=0,
                )
                for ei in range(e0, e1):
                    C_gu[ei] = None
                    C_dn[ei] = None
                w_gu_in, r_gu = _apply_qep_update_batched(w_gu_in, hg_b, cg_b, damp_gu, alpha=qep_alpha)
                w_dn_in, r_dn = _apply_qep_update_batched(w_dn_in, hd_b, cd_b, damp_dn, alpha=qep_alpha)
                qep_gu_rels.append(r_gu)
                qep_dn_rels.append(r_dn)
                del cg_b, cd_b
            q_gu, s_gu = quantize_gptq_w4_sym_batched(
                w_gu_in,
                hg_b,
                group_size=expert_group_size,
                damp=damp_gu,
                intra_actorder=intra_actorder,
                cd_passes=cd_passes,
            )
            q_dn, s_dn = quantize_gptq_w4_sym_batched(
                w_dn_in,
                hd_b,
                group_size=expert_group_size,
                damp=damp_dn,
                intra_actorder=intra_actorder,
                cd_passes=cd_passes,
            )
            del hg_b, hd_b, damp_gu, damp_dn, w_gu_in, w_dn_in
            gu_p_list.append(pack_sym_int_to_int32(q_gu, 4).cpu())
            gu_s_list.append(s_gu.cpu())
            dn_p_list.append(pack_sym_int_to_int32(q_dn, 4).cpu())
            dn_s_list.append(s_dn.cpu())
            del q_gu, s_gu, q_dn, s_dn
        save_tensors["experts.gu_packed"] = torch.cat(gu_p_list, dim=0)
        save_tensors["experts.gu_scale"] = torch.cat(gu_s_list, dim=0)
        save_tensors["experts.dn_packed"] = torch.cat(dn_p_list, dim=0)
        save_tensors["experts.dn_scale"] = torch.cat(dn_s_list, dim=0)
        cnts_sorted = sorted(exp_cnt)
        exp_stat_str = f"min/med/max={cnts_sorted[0]}/{cnts_sorted[n_experts // 2]}/{cnts_sorted[-1]}"
        qep_str = (
            f" qep_rel={sum(qep_gu_rels)/len(qep_gu_rels):.3f}/{sum(qep_dn_rels)/len(qep_dn_rels):.3f}"
            if qep_gu_rels
            else ""
        )
        del H_gu, H_dn, C_gu, C_dn, H_bar_gu, eye_dn, gu_p_list, gu_s_list, dn_p_list, dn_s_list
        layer.bf16_gu = None
        layer.bf16_dn = None
        torch.cuda.empty_cache()
        exp_sec = time.time() - t_exp

        # Install fast grouped-MM W4 experts & measure variance-normalized MoE W4 relative MSE
        layer.experts_mod = FrozenPackedExpertsW4(
            num_experts=n_experts,
            gu_packed=save_tensors["experts.gu_packed"].to(dev),
            gu_scale=save_tensors["experts.gu_scale"].to(dev),
            dn_packed=save_tensors["experts.dn_packed"].to(dev),
            dn_scale=save_tensors["experts.dn_scale"].to(dev),
            group_size=expert_group_size,
        )
        n_eval_m = min(batch_size, n_calib, n_eval_keep)
        with torch.no_grad():
            tb_m = target_eval_cpu[:n_eval_m].to(dev)
            ple_m = ple_embs[l][:n_eval_m].to(dev) if l in ple_embs else None
            in_m = student_cpu[:n_eval_m].to(dev) if (use_student_prop and student_cpu is not None) else prev_hidden_eval[:n_eval_m].to(dev)
            ob_m = layer(in_m, positions, ple_emb=ple_m)
            tb_var_m = max(float(tb_m.float().var().item()), 1e-12)
            moe_w4_mse = float(F.mse_loss(ob_m.float(), tb_m.float()).item())
            moe_w4_rel_mse = moe_w4_mse / tb_var_m
            del tb_m, ob_m, in_m
        moe_records.append({"layer": l, "moe_w4_mse": moe_w4_mse, "moe_w4_rel_mse": moe_w4_rel_mse})

        orig_w = {p: layer.get_proj(p).weight.detach().clone() for p in projs}
        all_dense_w8_eligible = w8_budget_frac >= 1.0 and all(int(orig_w[p].shape[1]) % w8_group_size == 0 for p in projs)

        if all_dense_w8_eligible:
            # Fast path: 100% W8A16-g128 dense — skip W4 GSQ training & RCO sweeps (saves ~25 min on Flash-Next)
            blk_sens: list[dict] = []
            with torch.no_grad():
                for p in projs:
                    q8, s8 = quantize_rtn_sym(orig_w[p], num_bits=8, group_size=w8_group_size, mse_grid=False)
                    p8 = pack_sym_int_to_int32(q8, 8)
                    save_tensors[f"{p}.w8_packed"] = p8.cpu()
                    save_tensors[f"{p}.w8_scale"] = s8.cpu()
                    if use_student_prop and student_cpu is not None and l + 1 < n_layers:
                        layer.set_proj(p, _BF16Linear(dequant_sym(q8, s8, w8_group_size)))
                for unit_name, unit_projs in FUSED_UNITS.items():
                    present = [p for p in unit_projs if p in orig_w]
                    if present:
                        blk_sens.append(
                            {
                                "layer": l,
                                "unit": unit_name,
                                "projs": present,
                                "err_w4": 0.0,
                                "err_w8": 0.0,
                                "target_var": tb_var_m,
                                "gain": 0.0,
                                "rel_gain": 0.0,
                                "extra_bytes": 0,
                            }
                        )
                if use_student_prop and student_cpu is not None and l + 1 < n_layers:
                    for b0 in range(0, kl_n_seqs, batch_size):
                        b1 = min(kl_n_seqs, b0 + batch_size)
                        ple_b = ple_embs[l][b0:b1].to(dev) if l in ple_embs else None
                        student_cpu[b0:b1] = layer(student_cpu[b0:b1].to(dev), positions, ple_emb=ple_b).cpu()
            _safe_save_safetensors(save_tensors, blk_file, stream.cache_dir)
            blk_file.parent.mkdir(parents=True, exist_ok=True)
            meta_file.write_text(
                json.dumps(
                    {
                        "rtn_mse": 0.0,
                        "gsq_mse": 0.0,
                        "tag": "ALL-W8-DENSE",
                        "moe_w4_mse": moe_w4_mse,
                        "moe_w4_rel_mse": moe_w4_rel_mse,
                        "sens": blk_sens,
                    }
                )
            )
            sens_records.extend(blk_sens)
            _log(
                f"layer {l:02d}/{n_layers} dense=100% W8-g{w8_group_size} (skipped W4 GSQ) "
                f"| MoE SwiGLU-H-GPTQ-g{expert_group_size} {n_experts}E {exp_stat_str} moe_rel={moe_w4_rel_mse:.6f}{qep_str} ({exp_sec:.1f}s) "
                f"[{time.time() - t0:.1f}s, total {time.time() - t_all:.0f}s]"
            )
            del layer, orig_w, save_tensors, prev_hidden_eval
            torch.cuda.empty_cache()
            continue

        # B. Differentiable GSQ W4A16-g32 on dense projections (first n_calib sequences)
        gsq_mods = {p: GSQLinearW4(orig_w[p], group_size=w4_group_size).to(dev) for p in projs}
        for p, gm in gsq_mods.items():
            layer.set_proj(p, gm)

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
                    ple_b = ple_embs[l][b0:b1].to(dev) if l in ple_embs else None
                    ob = layer(prev_hidden_eval[b0:b1].to(dev), positions, ple_emb=ple_b)
                    tot += F.mse_loss(ob.float(), target_eval_cpu[b0:b1].to(dev).float(), reduction="sum").item()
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
            ple_b = ple_embs[l][bidx].to(dev) if l in ple_embs else None
            ob = layer(prev_hidden_eval[bidx].to(dev), positions, ple_emb=ple_b)
            loss = F.mse_loss(ob.float(), target_eval_cpu[bidx].to(dev).float())
            loss.backward()
            opt.step()
            sched.step()

        gsq_mse = _eval_block_mse(use_rtn=False)
        use_gsq = math.isfinite(gsq_mse) and gsq_mse <= rtn_mse
        tag = "GSQ" if use_gsq else "RTN-FALLBACK"

        # Restore BF16 dense modules for per-unit RCO sensitivity
        for p in projs:
            layer.set_proj(p, _BF16Linear(orig_w[p]))

        w4_deq, w8_deq, w4_bytes, w8_bytes = {}, {}, {}, {}
        with torch.no_grad():
            for p in projs:
                q4, s4 = gsq_mods[p].export_quant() if use_gsq else (gsq_mods[p].rtn_q, gsq_mods[p].rtn_s)
                p4 = pack_sym_int_to_int32(q4, 4)
                save_tensors[f"{p}.w4_packed"] = p4.cpu()
                save_tensors[f"{p}.w4_scale"] = s4.cpu()
                w4_deq[p] = dequant_sym(q4, s4, w4_group_size)
                w4_bytes[p] = int(p4.numel() * 4 + s4.numel() * 2)

                if int(orig_w[p].shape[1]) % w8_group_size == 0:
                    q8, s8 = quantize_rtn_sym(orig_w[p], num_bits=8, group_size=w8_group_size, mse_grid=False)
                    p8 = pack_sym_int_to_int32(q8, 8)
                    save_tensors[f"{p}.w8_packed"] = p8.cpu()
                    save_tensors[f"{p}.w8_scale"] = s8.cpu()
                    w8_deq[p] = dequant_sym(q8, s8, w8_group_size)
                    w8_bytes[p] = int(p8.numel() * 4 + s8.numel() * 2)

            n_eval = min(8, n_calib)
            hb_s = prev_hidden_eval[:n_eval].to(dev)
            tb_s = target_eval_cpu[:n_eval].to(dev)
            tb_var = max(float(tb_s.float().var().item()), 1e-8)
            ple_s = ple_embs[l][:n_eval].to(dev) if l in ple_embs else None
            blk_sens: list[dict] = []

            for unit_name, unit_projs in FUSED_UNITS.items():
                present = [p for p in unit_projs if p in orig_w]
                if not present or not all(p in w8_deq for p in present):
                    continue

                def _eval_unit(w_map: dict[str, torch.Tensor]) -> float:
                    for p in present:
                        layer.get_proj(p).weight = w_map[p]
                    ob = layer(hb_s, positions, ple_emb=ple_s)
                    mse = F.mse_loss(ob.float(), tb_s.float()).item()
                    for p in present:
                        layer.get_proj(p).weight = orig_w[p]
                    return mse

                err_w4 = _eval_unit(w4_deq)
                err_w8 = _eval_unit(w8_deq)
                gain = max(0.0, err_w4 - err_w8)
                blk_sens.append(
                    {
                        "layer": l,
                        "unit": unit_name,
                        "projs": present,
                        "err_w4": err_w4,
                        "err_w8": err_w8,
                        "target_var": tb_var,
                        "gain": gain,
                        "rel_gain": gain / tb_var,
                        "extra_bytes": sum(w8_bytes[p] - w4_bytes[p] for p in present),
                    }
                )

        _safe_save_safetensors(save_tensors, blk_file, stream.cache_dir)
        blk_file.parent.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(
            json.dumps(
                {
                    "rtn_mse": rtn_mse,
                    "gsq_mse": gsq_mse,
                    "tag": tag,
                    "moe_w4_mse": moe_w4_mse,
                    "moe_w4_rel_mse": moe_w4_rel_mse,
                    "sens": blk_sens,
                }
            )
        )
        sens_records.extend(blk_sens)
        _log(
            f"layer {l:02d}/{n_layers} MSE: rtn={rtn_mse:.6f} -> gsq={gsq_mse:.6f} ({tag}) "
            f"| MoE Shrink-GPTQ-g{expert_group_size} {n_experts}E {exp_stat_str} ({exp_sec:.1f}s) "
            f"[{time.time() - t0:.1f}s, total {time.time() - t_all:.0f}s]"
        )

        if use_student_prop and student_cpu is not None and l + 1 < n_layers:
            with torch.no_grad():
                for p in projs:
                    layer.set_proj(p, _BF16Linear(w4_deq[p]))
                for b0 in range(0, kl_n_seqs, batch_size):
                    b1 = min(kl_n_seqs, b0 + batch_size)
                    ple_b = ple_embs[l][b0:b1].to(dev) if l in ple_embs else None
                    student_cpu[b0:b1] = layer(student_cpu[b0:b1].to(dev), positions, ple_emb=ple_b).cpu()
        del layer, gsq_mods, orig_w, save_tensors, w4_deq, w8_deq, opt, sched, prev_hidden_eval
        torch.cuda.empty_cache()

    if prefetch_fut is not None:
        prefetch_fut.result()
    prefetch_ex.shutdown(wait=True)

    # Final HC mixer + lm_head -> top-64 BF16 teacher logits + sanity check!
    if not teacher_pt.exists():
        fm_norm = stream.get_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", dev)
        fm_down = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev)
        fm_up = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev)
        lm_head_w = stream.get_bf16("lm_head.weight", dev)

        top_ids = torch.empty((N, T, 64), dtype=torch.int32)
        top_lp = torch.empty((N, T, 64), dtype=torch.float16)
        with torch.no_grad():
            for b0 in range(0, N, 2):
                b1 = min(N, b0 + 2)
                sample_h, _ = hc_mix_fn(hidden_cpu[b0:b1].to(dev), fm_norm, fm_down, fm_up, None, hc_count=hc_count, eps=eps)
                logits = F.linear(sample_h, lm_head_w).float()
                lp = F.log_softmax(logits, dim=-1)
                if b0 == 0:
                    tgt = seqs[0, 1 : T + 1].to(dev, dtype=torch.long)
                    ce0 = F.nll_loss(lp[0], tgt).item()
                    t1_0 = (logits[0].argmax(dim=-1) == tgt).float().mean().item()
                    _log(f"BF16 teacher sanity check: seq0 CE={ce0:.4f}, PPL={math.exp(min(ce0, 50)):.2f}, top1={t1_0*100:.1f}%")
                    if not math.isfinite(ce0) or ce0 > 6.0 or t1_0 < 0.35:
                        raise RuntimeError(f"BF16 teacher sanity check FAILED: CE={ce0:.4f}, top1={t1_0*100:.1f}%")
                vals, inds = torch.topk(lp, 64, dim=-1)
                top_ids[b0:b1] = inds.to(torch.int32).cpu()
                top_lp[b0:b1] = vals.to(torch.float16).cpu()
        del fm_norm, fm_down, fm_up, lm_head_w
        torch.cuda.empty_cache()
        torch.save({"seqs": seqs[:n_total], "top_ids": top_ids, "top_lp": top_lp}, teacher_pt)
        _log(f"saved BF16 teacher top-64 logits -> {teacher_pt}")

    return sens_records, moe_records, teacher_pt


def select_w8_moe_layers(moe_records: list[dict], k_layers: int) -> set[int]:
    if k_layers <= 0 or not moe_records:
        return set()
    ranked = sorted(moe_records, key=lambda r: float(r.get("moe_w4_rel_mse", r["moe_w4_mse"])), reverse=True)
    return {int(r["layer"]) for r in ranked[:k_layers]}


def build_qwen4_w8_moe_blocks(
    stream: HFShardStream,
    cfg: dict,
    work_dir: Path,
    w8_moe_layers: set[int],
) -> int:
    """Lazily quantize ONLY the selected top-K MoE layers' routed experts to W8A16-g128 (or g64 if I%128!=0)."""
    if not w8_moe_layers:
        return 128
    dev = torch.device("cuda:0")
    H_dim = int(cfg["hidden_size"])
    I_dim = int(cfg["moe_intermediate_size"])
    moe_w8_gs = 128 if (H_dim % 128 == 0 and I_dim % 128 == 0) else 64
    lp = "model.language_model.layers"
    for l in sorted(w8_moe_layers):
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        bt = load_file(str(blk_file), device="cpu")
        if "experts.w8_gu_packed" in bt and "experts.w8_dn_packed" in bt:
            H_in = int(bt["experts.w8_gu_packed"].shape[2]) * 4
            moe_w8_gs = H_in // int(bt["experts.w8_gu_scale"].shape[2])
            continue
        t0 = time.time()
        bf16_gu = stream.get_bf16(f"{lp}.{l}.mlp.experts.gate_up_proj", dev)
        bf16_dn = stream.get_bf16(f"{lp}.{l}.mlp.experts.down_proj", dev)
        E = int(bf16_gu.shape[0])
        gu_p, gu_s, dn_p, dn_s = [], [], [], []
        with torch.no_grad():
            for ei in range(E):
                q_gu, s_gu = quantize_rtn_sym(bf16_gu[ei], num_bits=8, group_size=moe_w8_gs, mse_grid=False)
                q_dn, s_dn = quantize_rtn_sym(bf16_dn[ei], num_bits=8, group_size=moe_w8_gs, mse_grid=False)
                gu_p.append(pack_sym_int_to_int32(q_gu, 8).cpu())
                gu_s.append(s_gu.cpu())
                dn_p.append(pack_sym_int_to_int32(q_dn, 8).cpu())
                dn_s.append(s_dn.cpu())
        bt["experts.w8_gu_packed"] = torch.stack(gu_p, dim=0)
        bt["experts.w8_gu_scale"] = torch.stack(gu_s, dim=0)
        bt["experts.w8_dn_packed"] = torch.stack(dn_p, dim=0)
        bt["experts.w8_dn_scale"] = torch.stack(dn_s, dim=0)
        _safe_save_safetensors(bt, blk_file, stream.cache_dir)
        del bf16_gu, bf16_dn, bt
        torch.cuda.empty_cache()
        _log(f"built W8A16-g{moe_w8_gs} RCO experts for MoE layer {l:02d} ({E}E, {time.time() - t0:.1f}s)")
    return moe_w8_gs


def select_rco_units(sens_records: list[dict], w8_budget_frac: float) -> set[tuple[int, str]]:
    if w8_budget_frac >= 1.0:
        return {(int(r["layer"]), str(r["unit"])) for r in sens_records}
    if w8_budget_frac <= 0.0:
        return set()
    total_extra = sum(r["extra_bytes"] for r in sens_records)
    budget = int(total_extra * w8_budget_frac)
    ranked = sorted(
        sens_records,
        key=lambda r: r.get("rel_gain", r["gain"]) / max(1, r["extra_bytes"]),
        reverse=True,
    )
    chosen: set[tuple[int, str]] = set()
    used = 0
    for r in ranked:
        metric = r.get("rel_gain", r["gain"])
        if used + r["extra_bytes"] <= budget and metric > 0:
            chosen.add((int(r["layer"]), str(r["unit"])))
            used += r["extra_bytes"]
    return chosen


# ---------------------------------------------------------------------------
# 9. Stage 3: End-to-End Scale + Norm KL-QAD on G4 (96 GB)
# ---------------------------------------------------------------------------


def run_stage3_kl_qad(
    stream: HFShardStream,
    cfg: dict,
    work_dir: Path,
    teacher_pt: Path,
    ple_embs: dict[int, torch.Tensor],
    w8_units: set[tuple[int, str]],
    w4_group_size: int,
    expert_group_size: int,
    w8_group_size: int,
    kl_n_seqs: int,
    kl_steps: int,
    kl_lr: float,
    kl_batch_size: int = 2,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 128,
    stage3_multi_gpu: str = "auto",
    pipeline_overlap: bool = True,
    expert_scale_mode: str = "factorized",
    scale_wd: float = 1e-4,
    kl_warmup_steps: int = 10,
    norm_lr_mult: float = 0.3,
    kl_eval_every: int = 10,
    train_router_hc: bool = False,
    router_lr_mult: float = 0.1,
    qat_moe_layers: set[int] | None = None,
    qat_lr: float = 0.04,
    polish_rounds: int = 0,
    polish_top_k_layers: int = 16,
    polish_refit_steps: int = 20,
    polish_min_exp_tokens: int = 128,
    polish_moe_layers: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Returns dict of optimized dense scales (`L{l}.{proj}.scale`), norms/BF16 weights, and expert deltas/packed."""
    from torch.utils.checkpoint import checkpoint

    w8_moe_layers = w8_moe_layers or set()
    qat_moe_layers = (qat_moe_layers or set()) - w8_moe_layers
    w8_tag = "_m" + "-".join(str(x) for x in sorted(w8_moe_layers)) if w8_moe_layers else ""
    sm_tag = f"_{expert_scale_mode}" if expert_scale_mode != "factorized" else ""
    rh_tag = "_rhc" if train_router_hc else ""
    qat_tag = f"_qat{len(qat_moe_layers)}" if qat_moe_layers else ""
    pol_tag = f"_pol{polish_rounds}k{polish_top_k_layers}" if polish_rounds > 0 else ""
    base_stage3_ckpt = work_dir / f"stage3_kl_qad_v3_{kl_n_seqs}{w8_tag}{sm_tag}{rh_tag}{qat_tag}_{kl_steps}.pt"
    stage3_ckpt = work_dir / f"stage3_kl_qad_v3_{kl_n_seqs}{w8_tag}{sm_tag}{rh_tag}{qat_tag}{pol_tag}_{kl_steps}.pt"
    if kl_steps > 0 and stage3_ckpt.exists():
        ck = torch.load(stage3_ckpt, map_location="cpu", weights_only=True)
        if ck.get("completed") and "export_scales" in ck and "export_norms" in ck and "export_expert_deltas" in ck:
            _log(f"reused completed Stage-3 v3 checkpoint {stage3_ckpt} (best_kl={ck.get('best_kl', float('nan')):.5f})")
            return ck

    dev = torch.device("cuda:0")
    n_layers = int(cfg["num_hidden_layers"])
    hc_count = int(cfg["hc_count"])
    eps = float(cfg["rms_norm_eps"])
    n_experts = int(cfg["num_experts"])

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
        split_l = n_layers
        layer_devs = [dev] * n_layers
        first_dev, head_dev = dev, dev
        dev_str = "1-GPU (cuda:0)"

    tdata = torch.load(teacher_pt, map_location="cpu", weights_only=True)
    seqs, top_ids, top_lp = tdata["seqs"], tdata["top_ids"], tdata["top_lp"]
    n_total, T = int(top_ids.shape[0]), int(top_ids.shape[1])
    positions_by_dev = {d: torch.arange(T, device=d, dtype=torch.long) for d in set(layer_devs)}

    _log(
        f"installing quantized Qwen4Exp student for Stage-3 Scale+Norm KL-QAD ({dev_str}, "
        f"w8_moe={sorted(w8_moe_layers)})..."
    )
    embed_w_cpu = stream.get_bf16("model.language_model.embed_tokens.weight", "cpu")
    fm_norm = nn.Parameter(
        stream.get_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", head_dev).float(), requires_grad=True
    )
    fm_down = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", head_dev)
    fm_up = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", head_dev)
    lm_head_w = stream.get_bf16("lm_head.weight", head_dev)

    layers = nn.ModuleList()
    trainable: list[nn.Parameter] = [fm_norm]
    trainable_names: list[str] = ["model.language_model.hyper_connection_mixer.hc_norm.weight"]
    router_hc_params: list[nn.Parameter] = []
    qat_params: list[nn.Parameter] = []
    dense_scale_mods: dict[tuple[int, str], FrozenScaleCTLinear] = {}
    norm_param_map: dict[str, nn.Parameter] = {"model.language_model.hyper_connection_mixer.hc_norm.weight": fm_norm}
    if train_router_hc and kl_steps > 0:
        fm_down = nn.Parameter(fm_down.float(), requires_grad=True)
        fm_up = nn.Parameter(fm_up.float(), requires_grad=True)
        for p_fm, fk in (
            (fm_down, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"),
            (fm_up, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"),
        ):
            trainable.append(p_fm)
            trainable_names.append(fk)
            router_hc_params.append(p_fm)
            norm_param_map[fk] = p_fm

    for l in range(n_layers):
        ldev = layer_devs[l]
        ltype = cfg["layer_types"][l]
        ple_t = _load_ple_tensors(stream, l, ldev) if (l + 1) in set(cfg["ple_layer_ids"]) else None
        lay = Qwen4LayerModule(l, cfg, ltype, ple_t=ple_t).to(ldev)
        lay.load_fixed_from_stream(stream, ldev)

        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        for unit_name, unit_projs in FUSED_UNITS.items():
            is_w8 = (l, unit_name) in w8_units
            nb = 8 if is_w8 else 4
            gs = w8_group_size if is_w8 else w4_group_size
            pfx = "w8" if is_w8 else "w4"
            for p in unit_projs:
                if f"{p}.{pfx}_packed" not in bt:
                    continue
                fmod = FrozenScaleCTLinear(bt[f"{p}.{pfx}_packed"].to(ldev), bt[f"{p}.{pfx}_scale"].to(ldev), nb, gs)
                lay.set_proj(p, fmod)
                dense_scale_mods[(l, p)] = fmod
                trainable.append(fmod.s_delta)
                trainable_names.append(f"L{l}.{p}.s_delta")

        is_w8_moe = l in w8_moe_layers and "experts.w8_gu_packed" in bt
        e_nb = 8 if is_w8_moe else 4
        e_gs = moe_w8_group_size if is_w8_moe else expert_group_size
        e_pfx = "experts.w8_" if is_w8_moe else "experts."
        is_qat_moe = (l in qat_moe_layers) and (not is_w8_moe) and (kl_steps > 0)
        lay.experts_mod = FrozenPackedExpertsW4(
            num_experts=n_experts,
            gu_packed=bt[f"{e_pfx}gu_packed"].to(ldev),
            gu_scale=bt[f"{e_pfx}gu_scale"].to(ldev),
            dn_packed=bt[f"{e_pfx}dn_packed"].to(ldev),
            dn_scale=bt[f"{e_pfx}dn_scale"].to(ldev),
            group_size=e_gs,
            trainable_scales=(kl_steps > 0),
            num_bits=e_nb,
            scale_mode=expert_scale_mode,
            qat_z=is_qat_moe,
        )
        if kl_steps > 0:
            exp_attrs = ("gu_s_delta", "dn_s_delta") if expert_scale_mode == "full" else ("gu_d_row", "gu_d_col", "dn_d_row", "dn_d_col")
            for p_attr in exp_attrs:
                p_exp = getattr(lay.experts_mod, p_attr)
                trainable.append(p_exp)
                trainable_names.append(f"L{l}.experts.{p_attr}")
            if is_qat_moe:
                qat_params.append(lay.experts_mod.gu_z_res)
                qat_params.append(lay.experts_mod.dn_z_res)
        del bt

        # Make layer norms trainable in FP32
        lp = f"model.language_model.layers.{l}"
        norm_specs = [
            ("ah_norm", f"{lp}.attn_hyper_connection.hc_norm.weight"),
            ("mh_norm", f"{lp}.mlp_hyper_connection.hc_norm.weight"),
        ]
        if ltype == "linear_attention":
            norm_specs.append(("gdn_norm", f"{lp}.linear_attn.norm.weight"))
        else:
            norm_specs.append(("q_norm", f"{lp}.self_attn.q_norm.weight"))
            norm_specs.append(("k_norm", f"{lp}.self_attn.k_norm.weight"))
        for attr, full_k in norm_specs:
            p_n = getattr(lay, attr)
            p_n.data = p_n.data.float()
            p_n.requires_grad_(True)
            trainable.append(p_n)
            trainable_names.append(full_k)
            norm_param_map[full_k] = p_n

        if train_router_hc and kl_steps > 0:
            rh_specs = [
                ("w_router", f"{lp}.mlp.gate.weight"),
                ("w_sgate", f"{lp}.mlp.shared_expert_gate.weight"),
                ("ah_down", f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
                ("ah_up", f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
                ("ah_inj", f"{lp}.attn_hyper_connection.block_inject_weight.weight"),
                ("mh_down", f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
                ("mh_up", f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
                ("mh_inj", f"{lp}.mlp_hyper_connection.block_inject_weight.weight"),
            ]
            for attr, full_k in rh_specs:
                buf_t = getattr(lay, attr)
                delattr(lay, attr)
                p_rh = nn.Parameter(buf_t.float(), requires_grad=True)
                setattr(lay, attr, p_rh)
                trainable.append(p_rh)
                trainable_names.append(full_k)
                router_hc_params.append(p_rh)
                norm_param_map[full_k] = p_rh

        layers.append(lay)

    gc.collect()
    for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()

    bs_kl = max(1, min(int(kl_batch_size), 8))
    grad_accum = max(1, 8 // bs_kl)
    expert_specs: set[tuple[int, int]] = {(expert_group_size, 4)}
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

    def _compute_kl_from_h(h_out: torch.Tensor, ids_b: torch.Tensor, lp_b: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        B_kl = int(h_out.shape[0])
        sample_h, _ = hc_mix_fn(h_out, fm_norm, fm_down, fm_up, None, hc_count=hc_count, eps=eps)
        kl_sum = None
        top1_sum = 0.0
        mass_gap_sum = 0.0
        n_chunks = 0
        t_chunk = max(64, 512 // max(1, B_kl))
        for t0 in range(0, T, t_chunk):
            t1 = min(T, t0 + t_chunk)
            h_c = sample_h[:, t0:t1]
            ids_c = ids_b[:, t0:t1].long()
            p_log_c = lp_b[:, t0:t1]

            def _kl_chunk(h_in: torch.Tensor, _ids=ids_c, _plog=p_log_c) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                logits = F.linear(h_in, lm_head_w).float()
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                q_log = logits.gather(-1, _ids) - lse
                p_log = _plog.float()
                p_raw = p_log.exp()
                p_sum = p_raw.sum(dim=-1, keepdim=True)
                p_scale = torch.where(p_sum > 1.0, 1.0 / p_sum.clamp_min(1.0), torch.ones_like(p_sum))
                p_raw = p_raw * p_scale
                p_log_adj = p_log + p_scale.log()
                q_raw = q_log.exp()
                p_tail = (1.0 - p_raw.sum(dim=-1)).clamp_min(1e-6)
                q_tail = (1.0 - q_raw.sum(dim=-1)).clamp_min(1e-6)
                kl_v = ((p_raw * (p_log_adj - q_log)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())).mean()
                t1_v = (logits.argmax(dim=-1) == _ids[..., 0]).float().mean().detach()
                mg_v = (q_raw.sum(dim=-1) - p_raw.sum(dim=-1)).mean().detach()
                return kl_v, t1_v, mg_v

            if torch.is_grad_enabled() and h_c.requires_grad:
                kl_c, t1_c, mg_c = checkpoint(_kl_chunk, h_c, use_reentrant=False)
            else:
                kl_c, t1_c, mg_c = _kl_chunk(h_c)
            kl_sum = kl_c if kl_sum is None else (kl_sum + kl_c)
            top1_sum += float(t1_c.item())
            mass_gap_sum += float(mg_c.item())
            n_chunks += 1
        return kl_sum / n_chunks, top1_sum / n_chunks, mass_gap_sum / n_chunks

    def _stage0_fwd(idx_list: list[int], grad: bool) -> torch.Tensor:
        ids_b_in = seqs[idx_list, :T].long()
        e = F.embedding(ids_b_in, embed_w_cpu).to(first_dev, non_blocking=True)
        h = e.repeat(1, 1, hc_count)
        pos0 = positions_by_dev[first_dev]
        for l in range(split_l):
            lay = layers[l]
            ple_b = ple_embs[l][idx_list].to(first_dev) if l in ple_embs else None
            if grad:
                h = checkpoint(lambda x, _l=lay, _p=ple_b: _l(x, pos0, ple_emb=_p), h, use_reentrant=False)
            else:
                h = lay(h, pos0, ple_emb=ple_b)
        return h

    def _stage1_fwd_bwd(
        h1_in: torch.Tensor,
        idx_list: list[int],
        ids_b: torch.Tensor,
        lp_b: torch.Tensor,
        loss_scale: float,
    ) -> tuple[torch.Tensor, float]:
        h_leaf = h1_in.detach().requires_grad_(True)
        h = h_leaf
        pos1 = positions_by_dev[head_dev]
        for l in range(split_l, n_layers):
            lay = layers[l]
            ple_b = ple_embs[l][idx_list].to(head_dev) if l in ple_embs else None
            h = checkpoint(lambda x, _l=lay, _p=ple_b: _l(x, pos1, ple_emb=_p), h, use_reentrant=False)
        kl, _, _ = _compute_kl_from_h(h, ids_b, lp_b)
        (kl / loss_scale).backward()
        return h_leaf.grad.detach(), float(kl.item())

    def _student_kl(idx_list: list[int], grad: bool) -> tuple[torch.Tensor, float, float]:
        ids_b_in = seqs[idx_list, :T].long()
        e = F.embedding(ids_b_in, embed_w_cpu).to(first_dev, non_blocking=True)
        h = e.repeat(1, 1, hc_count)
        for l in range(n_layers):
            lay = layers[l]
            ldev = layer_devs[l]
            if h.device != ldev:
                h = h.to(ldev)
            pos_l = positions_by_dev[ldev]
            ple_b = ple_embs[l][idx_list].to(ldev) if l in ple_embs else None
            if grad:
                h = checkpoint(lambda x, _l=lay, _p=ple_b, _pos=pos_l: _l(x, _pos, ple_emb=_p), h, use_reentrant=False)
            else:
                h = lay(h, pos_l, ple_emb=ple_b)
        if h.device != head_dev:
            h = h.to(head_dev)
        return _compute_kl_from_h(h, top_ids[idx_list].to(head_dev), top_lp[idx_list].to(head_dev))

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float]:
        kls, t1s, mgaps = [], [], []
        for i0 in range(kl_n_seqs, n_total, bs_kl):
            idxs = list(range(i0, min(n_total, i0 + bs_kl)))
            kl, t1, mg = _student_kl(idxs, grad=False)
            w_b = len(idxs)
            kls.append(kl.item() * w_b)
            t1s.append(t1 * w_b)
            mgaps.append(mg * w_b)
        n_v = max(1, n_total - kl_n_seqs)
        return sum(kls) / n_v, sum(t1s) / n_v, sum(mgaps) / n_v

    def _pack_export_dict(completed: bool, step: int, best_kl: float) -> dict:
        exp_deltas = {}
        exp_packed = {}
        for l in range(n_layers):
            em = layers[l].experts_mod
            if em is None or not em.trainable_scales:
                continue
            if em.scale_mode == "full":
                exp_deltas[l] = {
                    "mode": "full",
                    "gu_s_delta": em.gu_s_delta.detach().to(torch.float16).cpu().clone(),
                    "dn_s_delta": em.dn_s_delta.detach().to(torch.float16).cpu().clone(),
                }
            else:
                exp_deltas[l] = {
                    "gu_d_row": em.gu_d_row.detach().cpu().clone(),
                    "gu_d_col": em.gu_d_col.detach().cpu().clone(),
                    "dn_d_row": em.dn_d_row.detach().cpu().clone(),
                    "dn_d_col": em.dn_d_col.detach().cpu().clone(),
                }
            if em.qat_z:
                gp_new, dp_new = em.current_packed_int32()
                exp_packed[l] = {"gu_packed": gp_new, "dn_packed": dp_new}
            elif getattr(em, "packed_modified", False):
                exp_packed[l] = {
                    "gu_packed": em.gu_packed.detach().cpu().clone(),
                    "dn_packed": em.dn_packed.detach().cpu().clone(),
                }
        return {
            "completed": completed,
            "step": step,
            "best_kl": best_kl,
            "export_scales": {
                f"model.language_model.layers.{l}.{p}.weight_scale": m.current_scale_bf16().cpu().clone()
                for (l, p), m in dense_scale_mods.items()
            },
            "export_norms": {
                k: p.detach().to(torch.bfloat16).cpu().clone() for k, p in norm_param_map.items()
            },
            "export_expert_deltas": exp_deltas,
            "export_expert_packed": exp_packed,
        }

    best_kl, pre_t1, pre_mg = _eval_val()
    _log(f"pre-KL-QAD val: kl65={best_kl:.5f}, top1={pre_t1 * 100:.2f}%, top64_mass_delta={pre_mg:+.4f}")
    if kl_steps <= 0 and polish_rounds <= 0:
        result = _pack_export_dict(True, 0, best_kl)
        del layers, lm_head_w, fm_down, fm_up, embed_w_cpu
        gc.collect()
        for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        return result

    def _snap_param(p: nn.Parameter, name: str) -> torch.Tensor:
        if expert_scale_mode == "full" and ".experts." in name:
            return p.detach().to(torch.float16).cpu().clone()
        return p.detach().cpu().clone()

    def _load_ckpt_into_student(ck: dict) -> None:
        exp_sc = ck.get("export_scales", {})
        exp_nm = ck.get("export_norms", {})
        exp_ed = ck.get("export_expert_deltas", {})
        exp_ep = ck.get("export_expert_packed", {})
        with torch.no_grad():
            for (l_i, p_i), m_i in dense_scale_mods.items():
                ws_k = f"model.language_model.layers.{l_i}.{p_i}.weight_scale"
                if ws_k in exp_sc:
                    m_i.s_init.copy_(exp_sc[ws_k].to(device=m_i.s_init.device, dtype=torch.bfloat16))
                    m_i.s_delta.zero_()
            for k_n, p_n in norm_param_map.items():
                if k_n in exp_nm:
                    p_n.copy_(exp_nm[k_n].to(device=p_n.device, dtype=p_n.dtype))
            for l_i, ed in exp_ed.items():
                em = layers[int(l_i)].experts_mod
                if em is None:
                    continue
                if "gu_s_delta" in ed and em.gu_s_delta is not None:
                    em.gu_s_delta.copy_(ed["gu_s_delta"].to(device=em.gu_s_delta.device, dtype=em.gu_s_delta.dtype))
                    em.dn_s_delta.copy_(ed["dn_s_delta"].to(device=em.dn_s_delta.device, dtype=em.dn_s_delta.dtype))
                elif "gu_d_row" in ed and em.gu_d_row is not None:
                    em.gu_d_row.copy_(ed["gu_d_row"].to(device=em.gu_d_row.device, dtype=em.gu_d_row.dtype))
                    em.gu_d_col.copy_(ed["gu_d_col"].to(device=em.gu_d_col.device, dtype=em.gu_d_col.dtype))
                    em.dn_d_row.copy_(ed["dn_d_row"].to(device=em.dn_d_row.device, dtype=em.dn_d_row.dtype))
                    em.dn_d_col.copy_(ed["dn_d_col"].to(device=em.dn_d_col.device, dtype=em.dn_d_col.dtype))
            for l_i, ep in exp_ep.items():
                em = layers[int(l_i)].experts_mod
                if em is not None:
                    em.gu_packed.copy_(ep["gu_packed"].to(device=em.gu_packed.device))
                    em.dn_packed.copy_(ep["dn_packed"].to(device=em.dn_packed.device))
                    em.packed_modified = True

    resumed_base_for_polish = False
    if polish_rounds > 0 and kl_steps > 0 and base_stage3_ckpt != stage3_ckpt and base_stage3_ckpt.exists():
        ck_base = torch.load(base_stage3_ckpt, map_location="cpu", weights_only=True)
        if ck_base.get("completed") and "export_scales" in ck_base and "export_norms" in ck_base:
            _load_ckpt_into_student(ck_base)
            best_kl, res_t1, res_mg = _eval_val()
            _log(
                f"reused completed base Stage-3 ckpt {base_stage3_ckpt.name} for post-KL polish: "
                f"val_kl65={best_kl:.5f}, top1={res_t1 * 100:.2f}%, mass_delta={res_mg:+.4f}"
            )
            resumed_base_for_polish = True
            del ck_base

    def _run_scale_norm_steps(n_steps: int, lr_base: float, warmup_n: int, save_ckpt_path: Path | None) -> None:
        nonlocal best_kl
        best_snap = {i: _snap_param(p, trainable_names[i]) for i, p in enumerate(trainable)}
        best_qat_snap = {i: p.detach().cpu().clone() for i, p in enumerate(qat_params)}

        rh_id_set = {id(p) for p in router_hc_params}
        scale_params = [p for n, p in zip(trainable_names, trainable) if any(k in n for k in ("s_delta", "d_row", "d_col"))]
        norm_params = [
            p for n, p in zip(trainable_names, trainable)
            if not any(k in n for k in ("s_delta", "d_row", "d_col")) and id(p) not in rh_id_set
        ]
        opt_groups = [
            {"params": scale_params, "lr": lr_base, "weight_decay": scale_wd},
            {"params": norm_params, "lr": lr_base * norm_lr_mult, "weight_decay": 0.0},
        ]
        if router_hc_params:
            opt_groups.append({"params": router_hc_params, "lr": lr_base * router_lr_mult, "weight_decay": 0.0})
        opt = torch.optim.AdamW(opt_groups, foreach=True)
        warmup = max(0, min(int(warmup_n), max(0, n_steps // 4)))

        def _lr_lambda(step_idx: int) -> float:
            if warmup > 0 and step_idx < warmup:
                return 0.1 + 0.9 * float(step_idx + 1) / float(warmup)
            prog = float(step_idx - warmup) / float(max(1, n_steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        _log(
            f"Stage-3 KL-QAD schedule: steps={n_steps}, lr={lr_base:g}, warmup={warmup}, scale_mode={expert_scale_mode}, "
            f"scale_wd={scale_wd:g}, norm_lr_mult={norm_lr_mult:g}, train_router_hc={train_router_hc} "
            f"(router_lr_mult={router_lr_mult:g}), qat_layers={sorted(qat_moe_layers)} (qat_lr={qat_lr:g}), "
            f"micro_batch={bs_kl}, grad_accum={grad_accum} (eff_batch={bs_kl * grad_accum})"
        )

        pipe_pool = ThreadPoolExecutor(max_workers=2) if use_1f1b else None
        t_win = time.time()
        n_win = 0
        try:
            for step in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                tr_kl = 0.0
                mb_idxs = [torch.randint(0, kl_n_seqs, (bs_kl,)).tolist() for _ in range(grad_accum)]
                if use_1f1b and pipe_pool is not None:
                    h_mids: list[torch.Tensor | None] = [None] * grad_accum
                    g_mids: list[torch.Tensor | None] = [None] * grad_accum
                    torch.cuda.set_device(first_dev)
                    h_mids[0] = _stage0_fwd(mb_idxs[0], grad=True)
                    torch.cuda.current_stream(first_dev).synchronize()

                    for k in range(grad_accum):
                        h1_in = h_mids[k].detach().to(head_dev)
                        ids_k = top_ids[mb_idxs[k]].to(head_dev)
                        lp_k = top_lp[mb_idxs[k]].to(head_dev)
                        torch.cuda.current_stream(head_dev).synchronize()

                        def _run_s1(_h1=h1_in, _idxs=mb_idxs[k], _ids=ids_k, _lp=lp_k):
                            torch.cuda.set_device(head_dev)
                            g_d1, kl_v = _stage1_fwd_bwd(_h1, _idxs, _ids, _lp, float(grad_accum))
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
                                h_mids[_k + 1] = _stage0_fwd(mb_idxs[_k + 1], grad=True)
                            torch.cuda.current_stream(first_dev).synchronize()

                        f1 = pipe_pool.submit(_run_s1)
                        f0 = pipe_pool.submit(_run_s0)
                        g_d1, kl_v = f1.result()
                        f0.result()
                        g_mids[k] = g_d1.to(first_dev)
                        del g_d1, h1_in, ids_k, lp_k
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
                        kl, _, _ = _student_kl(idxs, grad=True)
                        (kl / grad_accum).backward()
                        tr_kl += kl.item() / grad_accum
                _clip_grad_norm_multidev(trainable, 1.0)
                opt.step()
                if qat_params:
                    lr_z = qat_lr * _lr_lambda(step - 1)
                    with torch.no_grad():
                        for zp in qat_params:
                            if zp.grad is None:
                                continue
                            g = zp.grad
                            rms = g.float().square().mean(dim=(1, 2), keepdim=True).sqrt()
                            active = rms > 1e-7
                            step_u = (g.float() / rms.clamp_min(1e-7)).clamp(-3.0, 3.0) * active.float()
                            zp.data.sub_((lr_z * step_u).to(zp.dtype)).clamp_(-1.5, 1.5)
                            zp.grad = None
                sched.step()
                n_win += 1

                if step % kl_eval_every == 0 or step == n_steps:
                    sec_step = (time.time() - t_win) / max(1, n_win)
                    val_kl, val_t1, val_mg = _eval_val()
                    mark = ""
                    if val_kl < best_kl:
                        best_kl = val_kl
                        best_snap = {i: _snap_param(p, trainable_names[i]) for i, p in enumerate(trainable)}
                        best_qat_snap = {i: p.detach().cpu().clone() for i, p in enumerate(qat_params)}
                        if save_ckpt_path is not None:
                            torch.save(_pack_export_dict(False, step, best_kl), save_ckpt_path)
                        mark = " *BEST*"
                    _log(
                        f"KL-QAD step {step}/{n_steps}: train_kl={tr_kl:.5f}, val_kl65={val_kl:.5f}, "
                        f"val_top1={val_t1 * 100:.2f}%, mass_delta={val_mg:+.4f} ({sec_step:.1f}s/step){mark}"
                    )
                    t_win = time.time()
                    n_win = 0
        finally:
            if pipe_pool is not None:
                pipe_pool.shutdown(wait=True)

        with torch.no_grad():
            for i, p in enumerate(trainable):
                p.copy_(best_snap[i].to(device=p.device, dtype=p.dtype))
            for i, p in enumerate(qat_params):
                p.copy_(best_qat_snap[i].to(device=p.device, dtype=p.dtype))
        del opt, sched, best_snap, best_qat_snap
        gc.collect()
        for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()

    if kl_steps > 0 and not resumed_base_for_polish:
        _run_scale_norm_steps(kl_steps, kl_lr, kl_warmup_steps, base_stage3_ckpt)
        if polish_rounds > 0 and base_stage3_ckpt != stage3_ckpt:
            torch.save(_pack_export_dict(True, kl_steps, best_kl), base_stage3_ckpt)

    # Optional deterministic curvature-gated post-KL ±1 integer polish (with held-out val_kl line search & rollback)
    if polish_rounds > 0:
        cand_layers = [
            l for l in (polish_moe_layers if polish_moe_layers is not None else list(range(n_layers)))
            if l not in w8_moe_layers and layers[l].experts_mod is not None and layers[l].experts_mod.num_bits == 4
        ]
        if polish_top_k_layers > 0:
            cand_layers = cand_layers[:polish_top_k_layers]

        def _polish_fwd_bwd_chunk(chunk_ls: list[int]) -> float:
            min_l = min(chunk_ls)
            n_mb = (kl_n_seqs + bs_kl - 1) // bs_kl
            tr_kl_sum = 0.0
            for i0 in range(0, kl_n_seqs, bs_kl):
                idxs = list(range(i0, min(kl_n_seqs, i0 + bs_kl)))
                ids_b_in = seqs[idxs, :T].long()
                with torch.no_grad():
                    e = F.embedding(ids_b_in, embed_w_cpu).to(first_dev, non_blocking=True)
                    h = e.repeat(1, 1, hc_count)
                    for l in range(min_l):
                        lay = layers[l]
                        ldev = layer_devs[l]
                        if h.device != ldev:
                            h = h.to(ldev)
                        ple_b = ple_embs[l][idxs].to(ldev) if l in ple_embs else None
                        h = lay(h, positions_by_dev[ldev], ple_emb=ple_b)
                h = h.detach().requires_grad_(True)
                for l in range(min_l, n_layers):
                    lay = layers[l]
                    ldev = layer_devs[l]
                    if h.device != ldev:
                        h = h.to(ldev)
                    pos_l = positions_by_dev[ldev]
                    ple_b = ple_embs[l][idxs].to(ldev) if l in ple_embs else None
                    h = checkpoint(lambda x, _l=lay, _p=ple_b, _pos=pos_l: _l(x, _pos, ple_emb=_p), h, use_reentrant=False)
                if h.device != head_dev:
                    h = h.to(head_dev)
                kl, _, _ = _compute_kl_from_h(h, top_ids[idxs].to(head_dev), top_lp[idxs].to(head_dev))
                (kl / float(n_mb)).backward()
                tr_kl_sum += float(kl.item()) * len(idxs)
            return tr_kl_sum / max(1, kl_n_seqs)

        for r_idx in range(1, polish_rounds + 1):
            t_r = time.time()
            # Size chunk dynamically from free VRAM on GPU 0 so it never OOMs on 35B or 125B
            sample_em = layers[cand_layers[0]].experts_mod
            gu_n, gu_k = int(sample_em.gu_packed.shape[1]), int(sample_em.gu_packed.shape[2]) * 8
            dn_n, dn_k = int(sample_em.dn_packed.shape[1]), int(sample_em.dn_packed.shape[2]) * 8
            per_layer_bytes = n_experts * (gu_n * gu_k + dn_n * dn_k) * 4
            free_b, _tot_b = torch.cuda.mem_get_info(layer_devs[cand_layers[0]])
            max_chunk = max(1, int((free_b - 14 * 1024**3) // max(1, per_layer_bytes)))
            _log(
                f"Post-KL integer polish round {r_idx}/{polish_rounds}: {len(cand_layers)} W4 MoE layers "
                f"(layers={cand_layers}, chunk_size={min(max_chunk, len(cand_layers))}, "
                f"min_exp_tok={polish_min_exp_tokens}, start_val_kl={best_kl:.5f})"
            )

            # Freeze scale/norm grads during the exact ∂KL/∂W pass
            saved_req = [p.requires_grad for p in trainable]
            for p in trainable:
                p.requires_grad_(False)
            round_improved = False
            try:
                for c0 in range(0, len(cand_layers), max_chunk):
                    chunk_ls = cand_layers[c0 : c0 + max_chunk]
                    for l in chunk_ls:
                        em = layers[l].experts_mod
                        ldev = em.gu_packed.device
                        em._polish_state = {
                            "gu": {
                                "g_acc": torch.zeros((n_experts, gu_n, gu_k), dtype=torch.float32, device=ldev),
                                "x2_sum": torch.zeros((n_experts, gu_k), dtype=torch.float32, device=ldev),
                                "tok_cnt": torch.zeros((n_experts,), dtype=torch.int64, device=ldev),
                            },
                            "dn": {
                                "g_acc": torch.zeros((n_experts, dn_n, dn_k), dtype=torch.float32, device=ldev),
                                "x2_sum": torch.zeros((n_experts, dn_k), dtype=torch.float32, device=ldev),
                                "tok_cnt": torch.zeros((n_experts,), dtype=torch.int64, device=ldev),
                            },
                        }

                    t_p = time.time()
                    tr_kl_full = _polish_fwd_bwd_chunk(chunk_ls)
                    _log(
                        f"  polish r{r_idx} chunk {chunk_ls}: exact {kl_n_seqs}-seq ∂KL/∂W pass done in "
                        f"{time.time() - t_p:.1f}s (train_kl={tr_kl_full:.5f})"
                    )

                    # Compute scale-invariant curvature-gated Newton scores in-place (score overwrites g_acc!)
                    cand_fracs = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
                    chunk_meta: dict[tuple[int, str], dict] = {}
                    with torch.no_grad():
                        for l in chunk_ls:
                            em = layers[l].experts_mod
                            gu_s, dn_s = em.current_scales_bf16()
                            for tag_p, packed_t, s_t, st in (
                                ("gu", em.gu_packed, gu_s, em._polish_state["gu"]),
                                ("dn", em.dn_packed, dn_s, em._polish_state["dn"]),
                            ):
                                E_p, N_p, Kp_p = packed_t.shape
                                K_p = Kp_p * 8
                                g_acc = st["g_acc"]
                                x_ms = st["x2_sum"] / st["tok_cnt"].clamp_min(1).unsqueeze(1).float()
                                x_floor = (x_ms + 1e-2 * x_ms.mean(dim=-1, keepdim=True)).clamp_min(1e-8)
                                q0 = _unpack_experts_wn_i8(packed_t, em.group_size, num_bits=4).reshape(E_p, N_p, K_p)
                                step_dir = -torch.sign(g_acc).to(torch.int8)
                                q_cand = (q0 + step_dir).clamp(-7, 7)
                                valid = (q_cand != q0) & (st["tok_cnt"] >= polish_min_exp_tokens).view(E_p, 1, 1)
                                s_exp = s_t.float().repeat_interleave(em.group_size, dim=-1)
                                denom = (s_exp * x_floor.unsqueeze(1)).clamp_min(1e-8)
                                g_acc.abs_().div_(denom)
                                g_acc.masked_fill_(~valid, 0.0)
                                flat_s = g_acc.reshape(-1)
                                stride = max(1, flat_s.numel() // 2_000_000)
                                samp = flat_s[::stride]
                                pos_samp = samp[samp > 0]
                                if pos_samp.numel() > 0:
                                    # Convert overall fraction p -> quantile over positive scores
                                    pos_ratio = float(pos_samp.numel()) / float(samp.numel())
                                    thresh = {
                                        p: float(torch.quantile(pos_samp, max(0.0, 1.0 - p / max(pos_ratio, 1e-9))).item())
                                        for p in cand_fracs
                                    }
                                else:
                                    thresh = {p: float("inf") for p in cand_fracs}
                                chunk_meta[(l, tag_p)] = {
                                    "orig_packed": packed_t.detach().cpu().clone(),
                                    "step_dir": step_dir,
                                    "score": g_acc,
                                    "thresh": thresh,
                                }
                            em._polish_state = None

                        def _apply_chunk_frac(p_frac: float) -> int:
                            total_flips = 0
                            for l in chunk_ls:
                                em = layers[l].experts_mod
                                for tag_p, packed_t in (("gu", em.gu_packed), ("dn", em.dn_packed)):
                                    md = chunk_meta[(l, tag_p)]
                                    thr = md["thresh"][p_frac]
                                    orig_p = md["orig_packed"].to(packed_t.device)
                                    if not math.isfinite(thr):
                                        packed_t.copy_(orig_p)
                                        continue
                                    E_p, N_p, Kp_p = orig_p.shape
                                    K_p = Kp_p * 8
                                    q0 = _unpack_experts_wn_i8(orig_p, em.group_size, num_bits=4).reshape(E_p, N_p, K_p)
                                    mask = md["score"] >= thr
                                    total_flips += int(mask.sum().item())
                                    q_new = torch.where(mask, (q0 + md["step_dir"]).clamp(-7, 7), q0)
                                    packed_t.copy_(pack_sym_int_to_int32(q_new, 4))
                            return total_flips

                        best_p = 0.0
                        best_p_kl = best_kl
                        best_p_t1 = 0.0
                        best_p_flips = 0
                        for p_frac in cand_fracs:
                            n_flips = _apply_chunk_frac(p_frac)
                            if n_flips == 0:
                                continue
                            v_kl, v_t1, _v_mg = _eval_val()
                            _log(f"    p={p_frac * 100:.2f}% ({n_flips / 1e6:.2f}M flips): val_kl65={v_kl:.5f}, top1={v_t1 * 100:.2f}%")
                            if v_kl < best_p_kl:
                                best_p_kl = v_kl
                                best_p_t1 = v_t1
                                best_p = p_frac
                                best_p_flips = n_flips

                        if best_p > 0.0:
                            _apply_chunk_frac(best_p)
                            for l in chunk_ls:
                                layers[l].experts_mod.packed_modified = True
                            _log(
                                f"  polish r{r_idx} chunk ACCEPTED p={best_p * 100:.2f}% ({best_p_flips / 1e6:.2f}M flips): "
                                f"val_kl65 {best_kl:.5f} -> {best_p_kl:.5f} (top1={best_p_t1 * 100:.2f}%)"
                            )
                            best_kl = best_p_kl
                            round_improved = True
                        else:
                            for l in chunk_ls:
                                em = layers[l].experts_mod
                                em.gu_packed.copy_(chunk_meta[(l, "gu")]["orig_packed"].to(em.gu_packed.device))
                                em.dn_packed.copy_(chunk_meta[(l, "dn")]["orig_packed"].to(em.dn_packed.device))
                            _log(f"  polish r{r_idx} chunk REJECTED (no p improved val_kl={best_kl:.5f}); rolled back")

                    del chunk_meta
                    gc.collect()
                    for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
                        with torch.cuda.device(d):
                            torch.cuda.empty_cache()
            finally:
                for l in cand_layers:
                    layers[l].experts_mod._polish_state = None
                for p, req in zip(trainable, saved_req):
                    p.requires_grad_(req)

            if round_improved and polish_refit_steps > 0:
                _log(f"  polish r{r_idx}: running {polish_refit_steps} scale+norm refit steps at lr={kl_lr * 0.3:g}...")
                _run_scale_norm_steps(polish_refit_steps, kl_lr * 0.3, min(3, polish_refit_steps // 4), stage3_ckpt)
            elif not round_improved:
                _log(f"Post-KL polish stopped after round {r_idx} ({time.time() - t_r:.1f}s, no improvement)")
                break
            else:
                _log(f"Post-KL polish round {r_idx} finished in {time.time() - t_r:.1f}s (val_kl={best_kl:.5f})")

    result = _pack_export_dict(True, kl_steps, best_kl)
    torch.save(result, stage3_ckpt)

    del layers, lm_head_w, fm_down, fm_up, embed_w_cpu
    gc.collect()
    for d in sorted({ld.index for ld in layer_devs} | {head_dev.index}):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# 10. Universal `compressed-tensors` Exporter (+ FP8 PLE + Baked Depth-5 MTP)
# ---------------------------------------------------------------------------


def build_qwen4_quantization_config(
    w8_units: set[tuple[int, str]],
    w4_group_size: int,
    expert_group_size: int,
    w8_group_size: int,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 128,
    n_layers: int = 0,
) -> dict:
    w8_moe_layers = w8_moe_layers or set()
    lp_re = re.escape("model.language_model.layers")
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
    if expert_group_size != w4_group_size:
        if w8_moe_layers and n_layers > 0:
            exp_w4_targets = [
                f"re:^{lp_re}\\.{l}\\.mlp\\.experts\\..*$"
                for l in range(n_layers)
                if l not in w8_moe_layers
            ]
        else:
            exp_w4_targets = ["re:.*mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"]
        config_groups["group_experts"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": exp_w4_targets,
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": expert_group_size,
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
    w8_targets = [
        f"model.language_model.layers.{l}.{proj}"
        for l, unit_name in sorted(w8_units)
        for proj in FUSED_UNITS[unit_name]
    ]
    moe_w8_targets = [f"re:^{lp_re}\\.{l}\\.mlp\\.experts\\..*$" for l in sorted(w8_moe_layers)]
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
        "ignore": list(IGNORE_PATTERNS),
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.17.1",
    }


def _load_mtp_overlay(mtp_spec: str, cache_dir: Path) -> dict[str, torch.Tensor]:
    if not mtp_spec:
        return {}
    if mtp_spec.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        rest = mtp_spec[len("hf://") :]
        parts = rest.split("/", 2)
        repo_id = f"{parts[0]}/{parts[1]}"
        fname = parts[2]
        local_p = hf_hub_download(repo_id, filename=fname, local_dir=str(cache_dir / "mtp_overlay"))
    else:
        local_p = mtp_spec
    tensors = load_file(str(local_p), device="cpu")
    _log(f"loaded Depth-5 MTP overlay ({len(tensors)} tensors) from {mtp_spec} for direct baking")
    return tensors


def export_qwen4_checkpoint(
    stream: HFShardStream,
    work_dir: Path,
    out_dir: Path,
    w8_units: set[tuple[int, str]],
    stage3_data: dict | None,
    ple_amax: float,
    w4_group_size: int,
    expert_group_size: int,
    w8_group_size: int,
    w8_moe_layers: set[int] | None = None,
    moe_w8_group_size: int = 128,
    fp8_ple: bool = True,
    mtp_overlay: str = "",
    hf_repo: str | None = None,
    hf_public: bool = False,
    stream_upload: bool = False,
    overwrite_hf: bool = False,
    max_shard_bytes: int = 4_500_000_000,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    w8_moe_layers = w8_moe_layers or set()
    cfg_raw = json.loads((stream.meta_dir / "config.json").read_text())
    text_cfg = cfg_raw["text_config"]
    n_layers = int(text_cfg["num_hidden_layers"])
    lp = "model.language_model.layers"

    export_scales = stage3_data.get("export_scales", {}) if stage3_data else {}
    export_norms = stage3_data.get("export_norms", {}) if stage3_data else {}
    export_expert_deltas = stage3_data.get("export_expert_deltas", {}) if stage3_data else {}
    export_expert_packed = stage3_data.get("export_expert_packed", {}) if stage3_data else {}
    mtp_replace = _load_mtp_overlay(mtp_overlay, stream.cache_dir)

    # Pre-index dense quantized keys + expert drop keys
    quant_replace: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    expert_key_drop: set[str] = set()
    n_w4_dense, n_w8_dense = 0, 0

    for l in range(n_layers):
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        for unit_name, unit_projs in FUSED_UNITS.items():
            is_w8 = (l, unit_name) in w8_units
            pfx = "w8" if is_w8 else "w4"
            pf = 4 if is_w8 else 8
            for p in unit_projs:
                if f"{p}.{pfx}_packed" not in bt:
                    continue
                orig_key = f"{lp}.{l}.{p}.weight"
                wp = bt[f"{p}.{pfx}_packed"].clone().contiguous()
                ws_k = f"{lp}.{l}.{p}.weight_scale"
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
        expert_key_drop.add(f"{lp}.{l}.mlp.experts.gate_up_proj")
        expert_key_drop.add(f"{lp}.{l}.mlp.experts.down_proj")
        del bt

    # Compute exact FP8 PLE global scale (matching Qwen4-35B-A3B-FP8)
    ple_scale_bf16 = torch.tensor([max(ple_amax, 1e-6) / 448.0], dtype=torch.bfloat16) if fp8_ple else None
    ple_scale_f32 = float(ple_scale_bf16.float().item()) if ple_scale_bf16 is not None else 1.0
    emitted_ple_scale = False

    hf_api = None
    existing_remote_sizes: dict[str, int] = {}
    if hf_repo:
        from huggingface_hub import HfApi

        hf_api = HfApi()
        hf_api.create_repo(hf_repo, private=not hf_public, exist_ok=True)
        if hf_public:
            if hasattr(hf_api, "update_repo_settings"):
                hf_api.update_repo_settings(repo_id=hf_repo, private=False)
            elif hasattr(hf_api, "update_repo_visibility"):
                hf_api.update_repo_visibility(repo_id=hf_repo, private=False)
        if stream_upload or overwrite_hf:
            try:
                existing_remote_sizes = {
                    f.path: int(getattr(f, "size", 0) or 0)
                    for f in hf_api.list_repo_tree(hf_repo, recursive=True)
                    if getattr(f, "size", None) is not None
                }
            except Exception as e:
                _log(f"  warning: could not list existing remote files ({e}); uploading all shards")
        vis = "public" if hf_public else "private"
        _log(
            f"HF upload target ready: https://huggingface.co/{hf_repo} "
            f"({vis}, stream_upload={stream_upload}, overwrite_hf={overwrite_hf}, existing_remote={len(existing_remote_sizes)} files)"
        )

    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 0
    weight_map: dict[str, str] = {}
    total_bytes = 0
    shard_names: list[str] = []
    upload_ex = ThreadPoolExecutor(max_workers=1) if (hf_api is not None and stream_upload) else None
    pending_upload: Future | None = None

    def _upload_and_unlink(sp_path: Path, sname_u: str, tot_b: int) -> None:
        hf_api.upload_file(path_or_fileobj=str(sp_path), path_in_repo=sname_u, repo_id=hf_repo)
        sp_path.unlink()
        _log(f"  uploaded & freed {sname_u} ({tot_b / 1024**3:.1f} GiB so far)")

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx, pending_upload
        if not cur_shard:
            return
        shard_idx += 1
        sname = f"model-part-{shard_idx:05d}.safetensors"
        shard_names.append(sname)
        for k in cur_shard:
            weight_map[k] = sname
        expected_bytes = cur_bytes
        remote_sz = existing_remote_sizes.get(sname)
        if (
            hf_api is not None
            and stream_upload
            and not overwrite_hf
            and remote_sz is not None
            and expected_bytes <= remote_sz <= expected_bytes + 64_000_000
        ):
            cur_shard = {}
            cur_bytes = 0
            _log(
                f"  skipped already-uploaded {sname} "
                f"({remote_sz / 1024**3:.2f} GiB on HF, {total_bytes / 1024**3:.1f} GiB so far)"
            )
            return
        sp = out_dir / sname
        save_file(cur_shard, str(sp), metadata={"format": "pt"})
        cur_shard = {}
        cur_bytes = 0
        if upload_ex is not None:
            if pending_upload is not None:
                pending_upload.result()
            pending_upload = upload_ex.submit(_upload_and_unlink, sp, sname, total_bytes)

    def _add(k: str, t: torch.Tensor) -> None:
        nonlocal cur_bytes, total_bytes
        tb = t.numel() * t.element_size()
        if cur_shard and cur_bytes + tb > max_shard_bytes:
            _flush()
        cur_shard[k] = t
        cur_bytes += tb
        total_bytes += tb

    # 1. Stream source shards (replacing dense linears, norms, MTP weights, and FP8-packing PLE)
    for sf_name in sorted(stream.shard_to_keys):
        for k in stream.shard_to_keys[sf_name]:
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
            elif k in mtp_replace:
                _add(k, mtp_replace[k].to(torch.bfloat16).clone().contiguous())
            elif fp8_ple and "ple_embedding.ngram_embedding.shard_" in k and k.endswith(".weight"):
                w = stream.get(k)
                w_fp8 = (w.float() / ple_scale_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                _add(k, w_fp8)
                if not emitted_ple_scale:
                    sc_key = k.rsplit(".shard_", 1)[0] + ".weight_scale"
                    _add(sc_key, ple_scale_bf16.clone())
                    emitted_ple_scale = True
            else:
                _add(k, stream.get(k).clone())
        stream.evict_shard(sf_name)

    # 2. Stream packed routed experts layer-by-layer with independent storage per tensor
    n_exp_total = 0
    for l in range(n_layers):
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        is_w8_moe = l in w8_moe_layers and "experts.w8_gu_packed" in bt
        e_pfx = "experts.w8_" if is_w8_moe else "experts."
        pf = 4 if is_w8_moe else 8
        gu_p = export_expert_packed[l]["gu_packed"] if l in export_expert_packed else bt[f"{e_pfx}gu_packed"]
        gu_s = bt[f"{e_pfx}gu_scale"]
        dn_p = export_expert_packed[l]["dn_packed"] if l in export_expert_packed else bt[f"{e_pfx}dn_packed"]
        dn_s = bt[f"{e_pfx}dn_scale"]
        if l in export_expert_deltas:
            ed = export_expert_deltas[l]
            if "gu_s_delta" in ed:
                gu_s = _apply_full_scale_bf16(gu_s, ed["gu_s_delta"])
                dn_s = _apply_full_scale_bf16(dn_s, ed["dn_s_delta"])
            else:
                gu_s = _apply_factorized_scale_bf16(gu_s, ed["gu_d_row"], ed["gu_d_col"])
                dn_s = _apply_factorized_scale_bf16(dn_s, ed["dn_d_row"], ed["dn_d_col"])
        E = int(gu_p.shape[0])
        half_i = int(gu_p.shape[1]) // 2
        H_in = int(gu_p.shape[2]) * pf
        H_out = int(dn_p.shape[1])
        I_in = int(dn_p.shape[2]) * pf
        for ei in range(E):
            base_e = f"{lp}.{l}.mlp.experts.{ei}"
            _add(f"{base_e}.gate_proj.weight_packed", gu_p[ei, :half_i].clone().contiguous())
            _add(f"{base_e}.gate_proj.weight_scale", gu_s[ei, :half_i].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.gate_proj.weight_shape", torch.tensor([half_i, H_in], dtype=torch.int64))
            _add(f"{base_e}.up_proj.weight_packed", gu_p[ei, half_i:].clone().contiguous())
            _add(f"{base_e}.up_proj.weight_scale", gu_s[ei, half_i:].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.up_proj.weight_shape", torch.tensor([half_i, H_in], dtype=torch.int64))
            _add(f"{base_e}.down_proj.weight_packed", dn_p[ei].clone().contiguous())
            _add(f"{base_e}.down_proj.weight_scale", dn_s[ei].to(torch.bfloat16).clone().contiguous())
            _add(f"{base_e}.down_proj.weight_shape", torch.tensor([H_out, I_in], dtype=torch.int64))
        n_exp_total += E
        del bt
    _flush()
    if pending_upload is not None:
        pending_upload.result()
    if upload_ex is not None:
        upload_ex.shutdown(wait=True)

    # If not stream-uploading, rename to standard model-00001-of-NNNNN.safetensors
    if not (hf_api is not None and stream_upload):
        n_shards = len(shard_names)
        rename_map = {}
        for i, sn in enumerate(shard_names, start=1):
            final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors" if n_shards > 1 else "model.safetensors"
            (out_dir / sn).rename(out_dir / final_name)
            rename_map[sn] = final_name
        weight_map = {k: rename_map[v] for k, v in weight_map.items()}

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
    )

    if fp8_ple:
        cfg_raw["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg_raw["quantization_config"] = build_qwen4_quantization_config(
        w8_units=w8_units,
        w4_group_size=w4_group_size,
        expert_group_size=expert_group_size,
        w8_group_size=w8_group_size,
        w8_moe_layers=w8_moe_layers,
        moe_w8_group_size=moe_w8_group_size,
        n_layers=n_layers,
    )
    (out_dir / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n")

    for item in stream.meta_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in (
            "config.json",
            "model.safetensors.index.json",
        ) and item.name.lower() != "readme.md":
            shutil.copy2(item, out_dir / item.name)

    _log(
        f"exported {out_dir}: {total_bytes / 1024**3:.2f} GiB across {len(shard_names)} shard(s) "
        f"({n_w4_dense} W4-g{w4_group_size} + {n_w8_dense} W8-g{w8_group_size} dense, "
        f"{n_exp_total} W4-g{expert_group_size} experts, fp8_ple={fp8_ple}, baked_mtp={len(mtp_replace)} keys)"
    )

    if hf_api is not None:
        if stream_upload:
            for item in sorted(out_dir.iterdir()):
                if item.is_file() and item.name.lower() != "readme.md":
                    hf_api.upload_file(path_or_fileobj=str(item), path_in_repo=item.name, repo_id=hf_repo)
        else:
            hf_api.upload_folder(folder_path=str(out_dir), repo_id=hf_repo, ignore_patterns=["README.md", "readme.md"])
        if overwrite_hf and existing_remote_sizes:
            keep_shards = set(weight_map.values())
            stale = [
                p for p in sorted(existing_remote_sizes)
                if p.endswith(".safetensors") and (p.startswith("model-part-") or p.startswith("model-")) and p not in keep_shards
            ]
            for sp in stale:
                try:
                    hf_api.delete_file(path_in_repo=sp, repo_id=hf_repo)
                    _log(f"  deleted stale remote shard {sp}")
                except Exception as e:
                    _log(f"  warning: could not delete stale remote shard {sp} ({e})")
        _log(f"HF upload complete: https://huggingface.co/{hf_repo}")


# ---------------------------------------------------------------------------
# 11. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Streaming BF16 Qwen4-35B-A3B & Qwen3.8-Flash-Next GSQ-RCO calibrator")
    p.add_argument("--preset", choices=list(PRESETS), default=None)
    p.add_argument("--model", default=None, help="HF repo ID or local BF16 model dir (overrides --preset)")
    p.add_argument("--drive-dir", default="/content/drive/MyDrive/strix-quants")
    p.add_argument("--local-cache", default="/content/strix-tmp-qwen4")
    p.add_argument("--max-cache-gb", type=float, default=40.0, help="LRU local SSD budget for streamed BF16 shards")
    p.add_argument("--hf-repo", default=None, help="Optional HF repo to upload exported checkpoint")
    p.add_argument("--hf-public", action="store_true", help="Create/upload HF repo as public (avoids 100 GB private quota)")
    p.add_argument("--stream-upload", action="store_true", help="Upload & delete each exported shard as it flushes (ideal for 125 GB Flash-Next)")
    p.add_argument("--overwrite-hf", action="store_true", help="Force re-upload of all shards to HF (disables skip-by-size) and prune stale shards")
    p.add_argument("--skip-drive-copy", action="store_true", help="Do not rsync exported checkpoint to Google Drive (use with --hf-repo)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--n-calib", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gsq-steps", type=int, default=150)
    p.add_argument("--gsq-lr", type=float, default=0.03)
    p.add_argument("--w4-group-size", type=int, default=32)
    p.add_argument("--expert-group-size", type=int, default=None, help="Expert W4 group size (default: 32 for qwen4-35b, 64 for flash-next)")
    p.add_argument("--w8-group-size", type=int, default=128)
    p.add_argument("--w8-budget-frac", type=float, default=1.0, help="Fraction of dense units in W8A16-g128 (default: 1.0 = 100%% W8 dense)")
    p.add_argument("--skip-kl", action="store_true")
    p.add_argument("--kl-n-seqs", type=int, default=256)
    p.add_argument("--kl-steps", type=int, default=160)
    p.add_argument("--kl-batch-size", type=int, default=2, help="Micro-batch size for Stage-3 KL-QAD (2-4 cuts full-model expert dequant overhead)")
    p.add_argument("--kl-lr", type=float, default=1e-4)
    p.add_argument("--kl-warmup-steps", type=int, default=10, help="Linear warmup steps (0.1x -> 1.0x) before cosine decay in Stage-3")
    p.add_argument("--norm-lr-mult", type=float, default=0.3, help="RMSNorm LR multiplier relative to --kl-lr in Stage-3")
    p.add_argument("--scale-wd", type=float, default=1e-4, help="AdamW weight decay on scale deltas in Stage-3 (e.g. 1e-2 for full scales)")
    p.add_argument("--kl-eval-every", type=int, default=10, help="Evaluate validation KL every N steps in Stage-3")
    p.add_argument(
        "--expert-scale-mode",
        default="factorized",
        choices=["factorized", "full"],
        help="Stage-3 expert scale parameterization: factorized (d_row+d_col) or full ([E,N,G] s_delta)",
    )
    p.add_argument(
        "--intra-actorder",
        action="store_true",
        help="Block-preserving group+intra-group Act-Order GPTQ (zero g_idx, 100%% Marlin compatible)",
    )
    p.add_argument(
        "--cd-passes",
        type=int,
        default=0,
        help="Post-GPTQ blocked vectorized Hessian Coordinate Descent + full-H_gg BF16 scale refinement passes (e.g. 3)",
    )
    p.add_argument(
        "--swiglu-w-balance",
        action="store_true",
        help="Extend SwiGLU smoothing grid with weight-column-RMS balanced (alpha_act, alpha_w) pairs",
    )
    p.add_argument(
        "--qep-alpha",
        type=float,
        default=0.0,
        help="Stage-1 Quantization Error Propagation (QEP) strength (e.g. 0.5; propagates quantized student activations & corrects W)",
    )
    p.add_argument(
        "--student-hessian",
        action="store_true",
        help="Propagate quantized student activations through Stage 1 for MoE Hessians even when --qep-alpha 0",
    )
    p.add_argument(
        "--polish-rounds",
        type=int,
        default=0,
        help="Post-KL deterministic full-dataset curvature-gated ±1 integer polish rounds (with val_kl line-search & rollback)",
    )
    p.add_argument(
        "--polish-top-k-layers",
        type=int,
        default=16,
        help="Number of highest-MSE W4 MoE layers to polish per round (0 = all W4 MoE layers)",
    )
    p.add_argument(
        "--polish-refit-steps",
        type=int,
        default=20,
        help="Short scale+norm AdamW refit steps after an accepted polish round",
    )
    p.add_argument(
        "--polish-min-exp-tokens",
        type=int,
        default=128,
        help="Minimum calibration tokens routed to an expert before allowing integer flips during polish",
    )
    p.add_argument("--arm-tag", default="", help="Optional work subdir for A/B arms sharing corpus_ple & teacher logits")
    p.add_argument("--skip-export", action="store_true", help="Skip final checkpoint export (for fast A/B screening arms)")
    p.add_argument(
        "--train-router-hc",
        action="store_true",
        help="Also fine-tune BF16 mlp.gate (router), shared_expert_gate, and HyperConnection weights in Stage-3",
    )
    p.add_argument("--router-lr-mult", type=float, default=0.1, help="LR multiplier for router + HyperConnection params in Stage-3")
    p.add_argument(
        "--qat-top-k-layers",
        type=int,
        default=0,
        help="Run end-to-end clamped-STE ±1 integer QAT on the top-K highest-MSE W4 MoE layers (zero optimizer state)",
    )
    p.add_argument("--qat-lr", type=float, default=0.04, help="Per-expert RMS-normalized step size for QAT z_res updates")
    p.add_argument("--moe-w8-layers", type=int, default=0, help="Promote top-K highest variance-normalized MSE MoE layers to W8A16-g128/g64 RCO")
    p.add_argument(
        "--stage3-multi-gpu",
        default="auto",
        choices=["auto", "on", "off"],
        help="2-GPU pipeline split in Stage-3 KL-QAD (auto = enabled when >=2 GPUs and GPU0 < 48 GiB)",
    )
    p.add_argument("--no-pipeline-overlap", action="store_true", help="Disable 2-GPU 1F1B pipeline overlap in Stage-3")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile fused expert dequant/grad_m kernels")
    p.add_argument("--no-fp8-ple", action="store_true", help="Keep PLE n-gram table in BF16 instead of FP8")
    p.add_argument("--mtp-overlay", default=None, help="Override Depth-5 MTP safetensors path or hf:// URI to bake")
    p.add_argument("--no-bake-mtp", action="store_true")
    p.add_argument(
        "--force-stage1",
        action="store_true",
        help="Clear cached Stage-1 blocks & Stage-3 ckpts (keeping corpus/PLE & teacher logits) to redo SwiGLU-Smooth GPTQ + Stage-3 v3",
    )
    p.add_argument(
        "--force-stage3",
        action="store_true",
        help="Clear only cached Stage-3 ckpts (reusing all Stage-1 blocks, PLE, and teacher logits)",
    )
    p.add_argument(
        "--auto-unassign",
        action="store_true",
        help="Disconnect & release the Colab VM (`google.colab.runtime.unassign()`) after upload completes",
    )
    args = p.parse_args()
    global _USE_TORCH_COMPILE_EXPERTS
    if args.no_compile:
        _USE_TORCH_COMPILE_EXPERTS = False

    assert args.preset or args.model, "Pass --preset qwen4-35b|flash-next|agent-venus-35b|agent-venus-125b OR --model <repo_or_dir>"
    preset_cfg = PRESETS[args.preset] if args.preset else {}
    repo_or_dir = args.model or preset_cfg["repo_id"]
    out_name = preset_cfg.get("out_name", Path(repo_or_dir).name + "-GSQ-W4A16")
    work_key = args.preset or Path(repo_or_dir).name.lower()
    expert_gs = args.expert_group_size or preset_cfg.get("expert_group_size", 32)
    mtp_overlay = "" if args.no_bake_mtp else (args.mtp_overlay if args.mtp_overlay is not None else preset_cfg.get("default_mtp_overlay", ""))

    drive_dir = Path(args.drive_dir)
    shared_work_dir = drive_dir / "work" / work_key
    shared_work_dir.mkdir(parents=True, exist_ok=True)
    work_dir = (shared_work_dir / args.arm_tag) if args.arm_tag else shared_work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.force_stage1:
        removed = 0
        for pat in ("block_*.safetensors", "block_*.json", "stage3_kl_qad*.pt"):
            for fp in work_dir.glob(pat):
                fp.unlink()
                removed += 1
        _log(f"--force-stage1: cleared {removed} Stage-1/Stage-3 files in {work_dir} (preserving PLE & teacher logits)")
    elif args.force_stage3:
        removed = 0
        for fp in work_dir.glob("stage3_kl_qad*.pt"):
            fp.unlink()
            removed += 1
        _log(f"--force-stage3: cleared {removed} Stage-3 file(s) in {work_dir} (preserving Stage-1 blocks, PLE & teacher logits)")
    cache_dir = Path(args.local_cache) / work_key
    out_dir = Path(args.local_cache) / "out" / out_name

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        _log(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GiB)")
    _log(
        f"Starting {work_key}{f' [{args.arm_tag}]' if args.arm_tag else ''}: src={repo_or_dir}, "
        f"expert_g={expert_gs}, intra_actorder={args.intra_actorder}, cd_passes={args.cd_passes}, "
        f"swiglu_w_bal={args.swiglu_w_balance}, qep_alpha={args.qep_alpha:g}, stu_h={args.student_hessian}, "
        f"scale_mode={args.expert_scale_mode}, polish={args.polish_rounds}x{args.polish_top_k_layers}, "
        f"fp8_ple={not args.no_fp8_ple}, mtp={mtp_overlay or 'stock'}"
    )

    stream = HFShardStream(repo_or_dir, cache_dir=cache_dir, max_cache_gb=args.max_cache_gb)
    cfg = json.loads((stream.meta_dir / "config.json").read_text())["text_config"]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(stream.meta_dir), trust_remote_code=True)
    n_total = max(args.n_calib, args.kl_n_seqs + 16)
    seqs, ple_embs, ple_amax = ensure_corpus_and_ple(stream, cfg, shared_work_dir, tokenizer, n_total, args.seq_len)

    sens, moe_recs, teacher_pt = run_stage1_and_teacher(
        stream=stream,
        cfg=cfg,
        work_dir=work_dir,
        seqs=seqs,
        ple_embs=ple_embs,
        n_calib=args.n_calib,
        kl_n_seqs=args.kl_n_seqs,
        batch_size=args.batch_size,
        gsq_steps=args.gsq_steps,
        gsq_lr=args.gsq_lr,
        w4_group_size=args.w4_group_size,
        expert_group_size=expert_gs,
        w8_group_size=args.w8_group_size,
        w8_budget_frac=args.w8_budget_frac,
        intra_actorder=args.intra_actorder,
        cd_passes=args.cd_passes,
        swiglu_w_balance=args.swiglu_w_balance,
        qep_alpha=args.qep_alpha,
        student_hessian=args.student_hessian,
        teacher_dir=shared_work_dir,
    )
    w8_units = select_rco_units(sens, args.w8_budget_frac)
    w8_moe_layers = select_w8_moe_layers(moe_recs, args.moe_w8_layers)
    polish_moe_layers = [
        int(r["layer"])
        for r in sorted(moe_recs, key=lambda r: float(r.get("moe_w4_rel_mse", r["moe_w4_mse"])), reverse=True)
        if int(r["layer"]) not in w8_moe_layers
    ]
    qat_moe_layers: set[int] = set()
    if args.qat_top_k_layers > 0 and moe_recs:
        rem = [r for r in moe_recs if int(r["layer"]) not in w8_moe_layers]
        qat_moe_layers = select_w8_moe_layers(rem, args.qat_top_k_layers)
    moe_w8_gs = build_qwen4_w8_moe_blocks(stream=stream, cfg=cfg, work_dir=work_dir, w8_moe_layers=w8_moe_layers)
    _log(
        f"RCO allocation: {len(w8_units)} W8A16-g{args.w8_group_size} fused units, "
        f"{len(sens) - len(w8_units)} W4A16-g{args.w4_group_size} | "
        f"MoE W8A16-g{moe_w8_gs} layers: {sorted(w8_moe_layers)} | QAT W4 layers: {sorted(qat_moe_layers)}"
    )

    stage3_data = None
    if not args.skip_kl:
        stage3_data = run_stage3_kl_qad(
            stream=stream,
            cfg=cfg,
            work_dir=work_dir,
            teacher_pt=teacher_pt,
            ple_embs=ple_embs,
            w8_units=w8_units,
            w4_group_size=args.w4_group_size,
            expert_group_size=expert_gs,
            w8_group_size=args.w8_group_size,
            kl_n_seqs=args.kl_n_seqs,
            kl_steps=args.kl_steps,
            kl_lr=args.kl_lr,
            kl_batch_size=args.kl_batch_size,
            w8_moe_layers=w8_moe_layers,
            moe_w8_group_size=moe_w8_gs,
            stage3_multi_gpu=args.stage3_multi_gpu,
            pipeline_overlap=not args.no_pipeline_overlap,
            expert_scale_mode=args.expert_scale_mode,
            scale_wd=args.scale_wd,
            kl_warmup_steps=args.kl_warmup_steps,
            norm_lr_mult=args.norm_lr_mult,
            kl_eval_every=args.kl_eval_every,
            train_router_hc=args.train_router_hc,
            router_lr_mult=args.router_lr_mult,
            qat_moe_layers=qat_moe_layers,
            qat_lr=args.qat_lr,
            polish_rounds=args.polish_rounds,
            polish_top_k_layers=args.polish_top_k_layers,
            polish_refit_steps=args.polish_refit_steps,
            polish_min_exp_tokens=args.polish_min_exp_tokens,
            polish_moe_layers=polish_moe_layers,
        )

    if args.skip_export:
        _log(f"--skip-export set; skipping checkpoint export for {work_key}{f' [{args.arm_tag}]' if args.arm_tag else ''}")
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        export_qwen4_checkpoint(
            stream=stream,
            work_dir=work_dir,
            out_dir=out_dir,
            w8_units=w8_units,
            stage3_data=stage3_data,
            ple_amax=ple_amax,
            w4_group_size=args.w4_group_size,
            expert_group_size=expert_gs,
            w8_group_size=args.w8_group_size,
            w8_moe_layers=w8_moe_layers,
            moe_w8_group_size=moe_w8_gs,
            fp8_ple=not args.no_fp8_ple,
            mtp_overlay=mtp_overlay,
            hf_repo=args.hf_repo,
            hf_public=args.hf_public,
            stream_upload=args.stream_upload,
            overwrite_hf=args.overwrite_hf,
        )

        if not args.skip_drive_copy and not (args.hf_repo and args.stream_upload):
            final_drive = drive_dir / out_name
            final_drive.mkdir(parents=True, exist_ok=True)
            _log(f"syncing {out_dir} -> {final_drive} ...")
            if out_dir.resolve() != final_drive.resolve():
                if shutil.which("rsync"):
                    subprocess.run(["rsync", "-ah", "--info=progress2", f"{out_dir}/", f"{final_drive}/"], check=True)
                else:
                    shutil.copytree(out_dir, final_drive, dirs_exist_ok=True)
            (final_drive / ".DONE").write_text(f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    stream.close()
    _log(f"=== ALL DONE: {work_key} ===")
    if args.auto_unassign:
        try:
            from google.colab import runtime  # type: ignore

            _log("--auto-unassign: releasing Colab runtime now...")
            time.sleep(2.0)
            runtime.unassign()
        except Exception as exc:
            _log(f"--auto-unassign skipped ({exc})")


if __name__ == "__main__":
    main()
