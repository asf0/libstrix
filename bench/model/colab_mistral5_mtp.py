# SPDX-License-Identifier: GPL-3.0-only
"""Colab G4 (RTX PRO 6000 96 GB) Depth-5 MTP drafter distiller for Mistral 5 /
NemoChonk-Nano-95B-A7B-Preview, matched to libstrix's serving precision.

Two-stage pipeline:
  1. Target rollout / teacher-logit capture: loads base checkpoint + our
     `strix_m5_overlay_v1` dense overlay on 96 GB G4, runs diverse English +
     code + math/reasoning + multilingual sequences, and caches
     `(token_ids, last_hidden_state[bf16], top64_ids[int32], top64_logp[bf16])`.
  2. Depth-5 MTP distillation: trains all 18 MTP tensors (including FP32
     `router_biases`) with frozen `embed_tokens`, `lm_head`, and native MXFP4
     MTP routed experts:
       - Serving-matched `dense_w8` (group-128 symmetric int8) straight-through
         fake-quant on the trainable MTP dense linears (matching vLLM's
         `Mistral5MTP` serving path, not Crucible's Q4 MTP).
       - 5 unrolled speculative depths with weights `[1.0, 0.9, 0.8, 0.7, 0.6]`,
         EAGLE-style hidden jitter (`--h-noise 0.02`) and stochastic rollout
         token feedback (`--rollout-prob 0.35`).
       - Full 262,144-vocab chunked top-64 forward KL + hard CE loss.
       - Saves best held-out Depth-5 drafter as `nemochonk-mtp-d5.safetensors`
         (~154 MB, standard Mistral `mtp_*` tensor names).

Example on Colab G4:
    python3 bench/model/colab_mistral5_mtp.py \
        --model /content/models/NemoChonk-Nano-95B-A7B-Preview \
        --dense-overlay /content/out/nemochonk-gsq-rco-lut16.safetensors \
        --work-dir /content/work/mtp_d5 \
        --out /content/out/nemochonk-mtp-d5.safetensors \
        --n-seqs 512 --seq-len 512 --epochs 5
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_mistral5_common import (
    CheckpointReader,
    NemoChonkBlock,
    RoutedMXFP4Experts,
    clamped_relu2,
    dequant_lut16,
    dequant_w8g32,
    load_tekken_tokenizer,
    parse_hybrid_pattern,
    rms_norm,
    sigmoid_bias_route,
    vllm_linear_prefix,
    wide_read_norm,
)


def log(msg: str) -> None:
    print(f"[mtp-d5 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fake_quant_w8_g128(w: torch.Tensor) -> torch.Tensor:
    """Straight-through symmetric int8 group-128 fake-quant matching libstrix dense_w8."""
    n, k = w.shape
    if k % 128 != 0:
        return w
    g = k // 128
    wg = w.float().reshape(n, g, 128)
    s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7) / 127.0).to(torch.bfloat16).float()
    q = torch.round(wg / s).clamp(-128, 127)
    dq = (q * s).reshape(n, k).to(w.dtype)
    return w + (dq - w).detach()


def build_rollout_corpus(
    model_dir: Path, n_seqs: int, seq_len: int, cache_path: Path
) -> torch.Tensor:
    if cache_path.is_file():
        t = torch.load(cache_path, map_location="cpu")
        if t.shape == (n_seqs, seq_len):
            log(f"loaded cached rollout corpus {tuple(t.shape)}")
            return t

    from datasets import load_dataset

    tok = load_tekken_tokenizer(model_dir)
    chunks: list[list[int]] = []

    def harvest(texts, target: int, label: str) -> None:
        buf: list[int] = []
        added = 0
        for txt in texts:
            if not txt or len(txt) < 48:
                continue
            buf.extend(tok.encode(txt, bos=False, eos=True))
            while len(buf) >= seq_len and added < target:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
                added += 1
            if added >= target:
                break
        log(f"rollout-corpus[{label}]: {added}/{target} seqs")

    n_code = int(n_seqs * 0.35)
    n_tool = int(n_seqs * 0.10)
    n_math = int(n_seqs * 0.20)
    n_en = int(n_seqs * 0.20)
    n_multi = n_seqs - n_code - n_tool - n_math - n_en

    try:
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        harvest(
            (f"### Instruction:\n{r['instruction']}\n### Response:\n{r['output']}" for r in ds_code),
            n_code,
            "code-python-alpaca",
        )
    except Exception:
        try:
            ds_code = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
            harvest(
                (f"### Instruction:\n{r['instruction']}\n### Response:\n{r['output']}" for r in ds_code),
                n_code,
                "code-alpaca",
            )
        except Exception as e:
            log(f"code dataset fallback ({e})")

    try:
        ds_tool = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
        harvest(
            (f"{r.get('system', '')}\n{r.get('chat', '')}" for r in ds_tool),
            n_tool,
            "tool-calling",
        )
    except Exception as e:
        log(f"tool dataset fallback ({e})")

    try:
        ds_math = load_dataset("openai/gsm8k", "main", split="train")
        harvest((f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_math), n_math, "gsm8k")
    except Exception:
        pass

    try:
        ds_en = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        harvest((r["text"] for r in ds_en), n_en, "wikitext-103")
    except Exception:
        ds_en = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        harvest((r["text"] for r in ds_en), n_en, "wikitext-2")

    try:
        ds_fr = load_dataset("wikimedia/wikipedia", "20231101.fr", split="train", streaming=True)
        harvest((r["text"] for r in ds_fr), max(n_multi // 2, 1), "wiki-fr")
        ds_de = load_dataset("wikimedia/wikipedia", "20231101.de", split="train", streaming=True)
        harvest((r["text"] for r in ds_de), n_multi - max(n_multi // 2, 1), "wiki-de")
    except Exception:
        pass

    if len(chunks) < n_seqs:
        ds_en = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        harvest((r["text"] for r in ds_en), n_seqs - len(chunks), "topup")

    t = torch.tensor(chunks[:n_seqs], dtype=torch.long)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t, cache_path)
    return t


def capture_target_rollouts(
    reader: CheckpointReader,
    dense_overlay_path: Path | None,
    tokens: torch.Tensor,
    out_path: Path,
    batch_size: int,
    device: torch.device,
) -> Path:
    if out_path.is_file():
        log(f"reusing cached target rollouts: {out_path}")
        return out_path

    p = reader.params
    eps = float(p.get("norm_eps", 1e-5))
    n_res = int(p["residual"]["wide_residual"]["num_residuals"])
    blocks_spec = parse_hybrid_pattern(p["hybrid_layer_pattern"])

    ov_meta = {}
    ov_handle = None
    if dense_overlay_path is not None and dense_overlay_path.is_file():
        ov_handle = safe_open(str(dense_overlay_path), framework="pt", device="cpu")
        ov_meta = json.loads((ov_handle.metadata() or {}).get("manifest", "{}"))
        log(f"applying dense overlay {dense_overlay_path.name} ({len(ov_meta)} entries) for rollout capture")

    embed_w = reader.get("tok_embeddings.weight", device).to(torch.bfloat16)
    n_seqs = tokens.shape[0]
    with torch.no_grad():
        hs = []
        for i in range(0, n_seqs, batch_size):
            hs.append(
                F.embedding(tokens[i : i + batch_size].to(device), embed_w)
                .unsqueeze(2)
                .repeat(1, 1, n_res, 1)
                .cpu()
            )
        streams = torch.cat(hs, dim=0)
    del embed_w
    torch.cuda.empty_cache()

    # Stream through all 40 blocks one at a time (tiny VRAM, zero OOM)
    t0 = time.time()
    for spec in blocks_spec:
        blk = NemoChonkBlock(spec, reader, device, predequant_experts=True)
        if ov_handle is not None:
            for k_attr in list(blk.linears.keys()):
                suffix = k_attr.replace("__", ".")
                vname = vllm_linear_prefix(spec.index, suffix)
                if vname in ov_meta:
                    fmt = ov_meta[vname]["format"]
                    wq = ov_handle.get_tensor(f"{vname}.weight").to(device)
                    ws = ov_handle.get_tensor(f"{vname}.weight_scale").to(device)
                    wdq = dequant_lut16(wq, ws) if fmt == "lut16g32" else dequant_w8g32(wq, ws)
                    lin = nn.Linear(wdq.shape[1], wdq.shape[0], bias=False, device=device, dtype=torch.bfloat16)
                    lin.weight.data.copy_(wdq)
                    blk.set_linear(suffix, lin)
            for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                nkey = f"model.layers.{spec.index}.{norm_attr}"
                if nkey in ov_meta and hasattr(blk, norm_attr):
                    getattr(blk, norm_attr).data.copy_(
                        ov_handle.get_tensor(f"{nkey}.weight").to(device, dtype=torch.bfloat16)
                    )
        outs = []
        with torch.no_grad():
            for i in range(0, n_seqs, batch_size):
                outs.append(blk(streams[i : i + batch_size].to(device)).cpu())
        streams = torch.cat(outs, dim=0)
        del blk
        torch.cuda.empty_cache()
        if (spec.index + 1) % 10 == 0 or spec.index == len(blocks_spec) - 1:
            log(f"rollout target block {spec.index + 1}/{len(blocks_spec)} ({time.time() - t0:.0f}s)")

    # Final readout + top-64 teacher logits
    readout_key = next((k for k in reader.weight_map if "readout" in k and "read_logit" in k), None)
    final_read = (
        reader.get(readout_key, device).float()
        if readout_key
        else torch.zeros(n_res, dtype=torch.float32, device=device)
    )
    final_norm = reader.get("norm.weight", device).to(torch.bfloat16)
    if ov_handle is not None and "model.norm" in ov_meta:
        final_norm = ov_handle.get_tensor("model.norm.weight").to(device, dtype=torch.bfloat16)
    lm_head_w = reader.get("output.weight", device).to(torch.bfloat16)

    hidden_out = []
    top_ids = []
    top_logp = []
    with torch.no_grad():
        for i in range(n_seqs):
            hn = wide_read_norm(streams[i : i + 1].to(device), final_read, final_norm, eps).squeeze(0)
            hidden_out.append(hn.cpu())
            logits = F.linear(hn, lm_head_w).float()
            lp = F.log_softmax(logits, dim=-1)
            tv, ti = torch.topk(lp, k=64, dim=-1)
            top_ids.append(ti.to(torch.int32).cpu())
            top_logp.append(tv.to(torch.bfloat16).cpu())

    payload = {
        "tokens": tokens,
        "hidden": torch.stack(hidden_out, dim=0),     # [N, T, D] bf16
        "top_ids": torch.stack(top_ids, dim=0),       # [N, T, 64] int32
        "top_logp": torch.stack(top_logp, dim=0),     # [N, T, 64] bf16
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    log(f"saved rollout dataset to {out_path} ({out_path.stat().st_size / 1024**3:.2f} GiB)")
    del streams, lm_head_w
    gc.collect()
    torch.cuda.empty_cache()
    return out_path


# ---------------------------------------------------------------------------
# Trainable Mistral5MTP single-layer module (exact parity with vLLM mtp.py)


class TrainableMistral5MTP(nn.Module):
    def __init__(self, reader: CheckpointReader, device: torch.device, fq_w8: bool = True) -> None:
        super().__init__()
        p = reader.params
        self.eps = float(p.get("norm_eps", 1e-5))
        self.clamp_scale = float(p.get("squared_relu_tanh_clamp_scale", 16.0))
        self.n_heads = int(p["n_heads"])
        self.n_kv_heads = int(p["n_kv_heads"])
        self.head_dim = int(p["head_dim"])
        self.routed_scale = float(p["moe"]["routed_scale"])
        self.topk = int(p["moe"]["num_experts_per_tok"])
        self.fq_w8 = fq_w8

        def _p(stem: str, dtype=torch.bfloat16) -> nn.Parameter:
            if reader.has(f"{stem}.weight"):
                w = reader.get_dequant_bf16(stem, device).to(dtype)
            else:
                w = reader.get(stem, device).to(dtype)
            return nn.Parameter(w.clone(), requires_grad=True)

        # All 18 trainable tensors matching Mistral checkpoint naming
        self.mtp_linear = _p("mtp_linear")
        self.mtp_norm_e = _p("mtp_norm_e")
        self.mtp_norm_h = _p("mtp_norm_h")
        self.mtp_norm = _p("mtp_norm")

        self.attn_norm = _p("mtp_layers.0.attention_norm")
        self.shortcut_norm = _p("mtp_layers.0.shortcut_moe_pre_norm")
        self.ffn_norm = _p("mtp_layers.0.ffn_norm")
        self.routed_norm = _p("mtp_layers.0.routed_expert_norm")

        self.wq = _p("mtp_layers.0.attention.wq")
        self.wk = _p("mtp_layers.0.attention.wk")
        self.wv = _p("mtp_layers.0.attention.wv")
        self.wo = _p("mtp_layers.0.attention.wo")

        self.gate = _p("mtp_layers.0.gate")
        self.router_biases = nn.Parameter(
            reader.get("mtp_layers.0.router_biases", device).float().clone(),
            requires_grad=True,
        )
        self.routed_down = _p("mtp_layers.0.routed_expert_down_proj")
        self.routed_up = _p("mtp_layers.0.routed_expert_up_proj")
        self.sh_w1 = _p("mtp_layers.0.shared_experts.w1")
        self.sh_w2 = _p("mtp_layers.0.shared_experts.w2")

        # Frozen MTP routed experts pre-dequantized once into BF16 (~6 GiB VRAM on G4)
        # so training skips ~5,000 MXFP4 dequants per batch (~5-8x faster epochs!).
        self.experts = RoutedMXFP4Experts.from_checkpoint(
            reader, "mtp_layers.0", int(p["moe"]["num_experts"]), device, predequant_bf16=True
        )

    def _lin(self, x: torch.Tensor, w: torch.Tensor, use_fq: bool = True) -> torch.Tensor:
        if use_fq and self.fq_w8:
            w = fake_quant_w8_g128(w)
        return F.linear(x, w)

    def forward(self, hidden_states: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        # hidden_states, inputs_embeds: [B, T, D]
        B, T, D = hidden_states.shape
        e_n = rms_norm(inputs_embeds, self.mtp_norm_e, self.eps)
        h_n = rms_norm(hidden_states, self.mtp_norm_h, self.eps)
        x = self._lin(torch.cat([e_n, h_n], dim=-1), self.mtp_linear)

        # Matches vLLM Mistral5MTPDecoderLayer.forward:
        # shortcut_in consumes pre-attention residual `x`!
        shortcut_in = x
        normed_attn = rms_norm(x, self.attn_norm, self.eps)

        q = self._lin(normed_attn, self.wq).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._lin(normed_attn, self.wk).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self._lin(normed_attn, self.wv).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True, scale=self.head_dim ** -0.5
        )
        attn_out = self._lin(attn.transpose(1, 2).reshape(B, T, -1), self.wo)

        residual = x + attn_out
        normed_ffn = rms_norm(residual, self.ffn_norm, self.eps)

        # Latent MoE + shared expert
        sc_normed = rms_norm(shortcut_in, self.shortcut_norm, self.eps).reshape(B * T, D)
        routed_in = self._lin(sc_normed, self.routed_down)
        # Router gate stays BF16 (no w8 fake-quant, matches _StrixBf16GateMethod)
        gate_logits = self._lin(sc_normed, self.gate, use_fq=False)
        tw, tids = sigmoid_bias_route(
            gate_logits, self.router_biases, topk=self.topk, routed_scale=self.routed_scale
        )
        routed = self.experts(routed_in, tids, tw)
        routed = rms_norm(routed, self.routed_norm, self.eps)
        routed = self._lin(routed, self.routed_up).reshape(B, T, D)

        sh_h = clamped_relu2(self._lin(normed_ffn, self.sh_w1), self.clamp_scale)
        shared = self._lin(sh_h, self.sh_w2)
        out = residual + routed + shared
        return rms_norm(out, self.mtp_norm, self.eps)

    def state_dict_mistral(self) -> dict[str, torch.Tensor]:
        return {
            "mtp_linear.weight": self.mtp_linear.detach().to(torch.bfloat16).cpu(),
            "mtp_norm_e.weight": self.mtp_norm_e.detach().to(torch.bfloat16).cpu(),
            "mtp_norm_h.weight": self.mtp_norm_h.detach().to(torch.bfloat16).cpu(),
            "mtp_norm.weight": self.mtp_norm.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.attention_norm.weight": self.attn_norm.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.shortcut_moe_pre_norm.weight": self.shortcut_norm.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.ffn_norm.weight": self.ffn_norm.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.routed_expert_norm.weight": self.routed_norm.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.attention.wq.weight": self.wq.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.attention.wk.weight": self.wk.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.attention.wv.weight": self.wv.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.attention.wo.weight": self.wo.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.gate.weight": self.gate.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.router_biases": self.router_biases.detach().to(torch.float32).cpu(),
            "mtp_layers.0.routed_expert_down_proj.weight": self.routed_down.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.routed_expert_up_proj.weight": self.routed_up.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.shared_experts.w1.weight": self.sh_w1.detach().to(torch.bfloat16).cpu(),
            "mtp_layers.0.shared_experts.w2.weight": self.sh_w2.detach().to(torch.bfloat16).cpu(),
        }


@torch.no_grad()
def evaluate_mtp(
    mtp: TrainableMistral5MTP,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    data: dict[str, torch.Tensor],
    val_indices: list[int],
    depths: int,
    device: torch.device,
) -> dict[str, float]:
    mtp.eval()
    acc_hits = [0] * depths
    chain_hits = [0] * depths
    total = 0

    for idx in val_indices:
        toks = data["tokens"][idx].to(device)         # [T]
        h0 = data["hidden"][idx].to(device)           # [T, D]
        teacher_top1 = data["top_ids"][idx, :, 0].to(device)  # [T]
        T = toks.shape[0]
        valid = T - depths - 1
        if valid <= 0:
            continue

        h_cur = h0[:valid].unsqueeze(0)
        # At depth d (0-indexed), predicting position t + d + 1 from h at t + d and token at t + d + 1
        # Standard MTP shift: at step 0, input token is t+1 (next token), predicts t+2
        # (matching vLLM's EAGLE/MTP convention: target hidden at t + next_token t+1 -> predicts t+2).
        alive = torch.ones(valid, dtype=torch.bool, device=device)
        for d in range(depths):
            inp_tok = toks[d + 1 : d + 1 + valid] if d == 0 else prev_pred
            emb = F.embedding(inp_tok, embed_w).unsqueeze(0)
            h_next = mtp(h_cur, emb)
            logits = F.linear(h_next.squeeze(0), lm_head_w)
            pred = logits.argmax(dim=-1)
            tgt = teacher_top1[d + 1 : d + 1 + valid]
            match = pred == tgt
            acc_hits[d] += int(match.sum().item())
            alive = alive & match
            chain_hits[d] += int(alive.sum().item())
            h_cur = h_next
            prev_pred = pred
        total += valid

    metrics = {}
    exp_tok = 1.0
    for d in range(depths):
        r = acc_hits[d] / max(total, 1)
        cr = chain_hits[d] / max(total, 1)
        metrics[f"d{d + 1}_acc"] = r
        metrics[f"d{d + 1}_chain"] = cr
        exp_tok += cr
    metrics["expected_tok_per_step"] = exp_tok
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dense-overlay", default="", help="optional strix_m5_overlay_v1 dense overlay")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seqs", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--capture-batch", type=int, default=8)
    ap.add_argument("--depths", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--h-noise", type=float, default=0.02)
    ap.add_argument("--rollout-prob", type=float, default=0.35)
    ap.add_argument("--ce-weight", type=float, default=0.15)
    ap.add_argument("--no-fq-w8", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    model_dir = Path(args.model)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    reader = CheckpointReader(model_dir)

    tokens = build_rollout_corpus(
        model_dir, args.n_seqs, args.seq_len, work_dir / "rollout_tokens.pt"
    )
    rollout_path = capture_target_rollouts(
        reader,
        Path(args.dense_overlay) if args.dense_overlay else None,
        tokens,
        work_dir / "target_rollouts.pt",
        args.capture_batch,
        device,
    )

    data = torch.load(rollout_path, map_location="cpu")
    n_total = data["tokens"].shape[0]
    val_idx = [i for i in range(n_total) if i % 10 == 0]
    train_idx = [i for i in range(n_total) if i % 10 != 0]
    log(f"MTP train={len(train_idx)} seqs, val={len(val_idx)} seqs, depths={args.depths}")

    embed_w = reader.get("tok_embeddings.weight", device).to(torch.bfloat16)
    lm_head_w = reader.get("output.weight", device).to(torch.bfloat16)
    mtp = TrainableMistral5MTP(reader, device, fq_w8=not args.no_fq_w8)

    base_metrics = evaluate_mtp(mtp, embed_w, lm_head_w, data, val_idx, args.depths, device)
    log(f"baseline stock MTP: {json.dumps({k: round(v, 4) for k, v in base_metrics.items()})}")

    depth_w = [max(0.5, 1.0 - 0.1 * d) for d in range(args.depths)]
    opt = torch.optim.AdamW(mtp.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    total_steps = args.epochs * ((len(train_idx) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.1)

    best_tok = base_metrics["expected_tok_per_step"]
    best_state = mtp.state_dict_mistral()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        mtp.train()
        perm = torch.randperm(len(train_idx)).tolist()
        ep_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for b0 in range(0, len(perm), args.batch_size):
            batch_ids = [train_idx[j] for j in perm[b0 : b0 + args.batch_size]]
            toks = data["tokens"][batch_ids].to(device)         # [B, T]
            h0 = data["hidden"][batch_ids].to(device)           # [B, T, D]
            t_ids = data["top_ids"][batch_ids].long().to(device)   # [B, T, 64]
            t_lp = data["top_logp"][batch_ids].float().to(device)  # [B, T, 64]
            B, T = toks.shape
            valid = T - args.depths - 1

            opt.zero_grad(set_to_none=True)
            h_cur = h0[:, :valid]
            if args.h_noise > 0:
                std = h_cur.float().std(dim=-1, keepdim=True).clamp_min(1e-4)
                h_cur = (h_cur.float() + torch.randn_like(h_cur, dtype=torch.float32) * (args.h_noise * std)).to(
                    torch.bfloat16
                )

            batch_loss = 0.0
            prev_pred = None
            for d in range(args.depths):
                gt_inp = toks[:, d + 1 : d + 1 + valid]
                if d > 0 and prev_pred is not None and args.rollout_prob > 0:
                    use_pred = torch.rand_like(gt_inp, dtype=torch.float32) < args.rollout_prob
                    inp_tok = torch.where(use_pred, prev_pred, gt_inp)
                else:
                    inp_tok = gt_inp

                emb = F.embedding(inp_tok, embed_w)
                h_next = mtp(h_cur, emb)

                # Chunked full-262K-vocab top-64 KL + CE loss on detached leaf,
                # then single backward pass into h_next (keeps peak logits VRAM tiny).
                ti_d = t_ids[:, d + 1 : d + 1 + valid]    # [B, valid, 64]
                tlp_d = t_lp[:, d + 1 : d + 1 + valid]    # [B, valid, 64]
                tp_d = tlp_d.exp()
                h_leaf = h_next.detach().reshape(-1, h_next.shape[-1]).requires_grad_(True)
                ti_flat = ti_d.reshape(-1, 64)
                tlp_flat = tlp_d.reshape(-1, 64)
                tp_flat = tp_d.reshape(-1, 64)
                N_tok = h_leaf.shape[0]
                preds = []
                d_loss_val = 0.0
                chunk = 256
                for c0 in range(0, N_tok, chunk):
                    c1 = min(N_tok, c0 + chunk)
                    logits = F.linear(h_leaf[c0:c1], lm_head_w).float()
                    with torch.no_grad():
                        preds.append(logits.argmax(dim=-1))
                    s_lp = F.log_softmax(logits, dim=-1)
                    s_top = s_lp.gather(-1, ti_flat[c0:c1])
                    kl = (tp_flat[c0:c1] * (tlp_flat[c0:c1] - s_top)).sum(dim=-1).mean()
                    ce = -s_top[:, 0].mean()
                    loss_c = depth_w[d] * (kl + args.ce_weight * ce) * ((c1 - c0) / N_tok)
                    loss_c.backward()
                    d_loss_val += float(loss_c.item())
                h_next.backward(
                    h_leaf.grad.reshape_as(h_next), retain_graph=(d + 1 < args.depths)
                )
                batch_loss += d_loss_val
                prev_pred = torch.cat(preds, dim=0).reshape(B, valid)
                h_cur = h_next

            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += batch_loss
            n_batches += 1

        val_m = evaluate_mtp(mtp, embed_w, lm_head_w, data, val_idx, args.depths, device)
        log(
            f"epoch {epoch}/{args.epochs} ({time.time() - t0:.1f}s) "
            f"loss={ep_loss / max(n_batches, 1):.4f} "
            f"val={json.dumps({k: round(v, 4) for k, v in val_m.items()})}"
        )
        if val_m["expected_tok_per_step"] >= best_tok:
            best_tok = val_m["expected_tok_per_step"]
            best_state = mtp.state_dict_mistral()
            save_file(best_state, str(work_dir / f"mtp_epoch{epoch}.safetensors"))

    save_file(
        best_state,
        str(out_path),
        metadata={
            "strix_mtp_overlay_version": "1",
            "base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "expected_tok_per_step": f"{best_tok:.4f}",
        },
    )
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    log(
        f"wrote {out_path} ({out_path.stat().st_size / 1024**2:.1f} MiB, "
        f"expected_tok_per_step={best_tok:.4f}, sha256={h[:16]}...)"
    )


if __name__ == "__main__":
    main()
