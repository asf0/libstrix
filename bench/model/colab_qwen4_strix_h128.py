# SPDX-License-Identifier: GPL-3.0-only
"""Strix-Halo-exclusive Hadamard-128 + LUT16 + 3L RCO INT8 + Baked W8+H128 Dense
Overlay + Stage-3 2-GPU 1F1B KL-QAD + FP8 PLE + Baked Depth-5 MTP calibrator
for `Qwen4-35B-A3B` on Dual AMD R9700 (`desktop.lan`) or Colab G4.

Produces a standalone `Qwen4-35B-A3B-Strix-Mix-H128` checkpoint:
  - 37 routed MoE layers: `W4A16-LUT16-g16 + Hadamard-128` (Empirical Bayes
    shrinkage GPTQ + Stage-3 KL-QAD factorized scales)
  - 3 highest-RCO MoE layers: per-channel `INT8 + Hadamard-128` (exact
    `CompressedTensorsW8A8Int8MoEMethod` schema matching `Qwen4-35B-A3B-Strix-Mixed16`)
  - 100% of 128-aligned dense linears (`qkv_proj`, `o_proj`, `in_proj_qkvz`,
    `out_proj`, `shared_expert.gate_up_proj`, `shared_expert.down_proj`):
    baked `strix_overlay.safetensors` (`w8g32 -> w8g128` + `hadamard128=True`
    + KL-QAD tuned scales; BF16 originals kept on disk for fallback safety)
  - KL-QAD polished RMSNorms written directly into checkpoint shards
  - FP8 (`float8_e4m3fn`) PLE n-gram table + baked Depth-5 MTP (`qwen4-mtp-d5.safetensors`)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from colab_mistral5_common import GROUP_SIZE  # noqa: E402
from colab_qwen4_gsq_rco import (  # noqa: E402
    FUSED_UNITS,
    HFShardStream,
    Qwen4LayerModule,
    _clip_grad_norm_multidev,
    _layer_projs,
    _load_bf16_layer,
    _load_mtp_overlay,
    _load_ple_tensors,
    _safe_save_safetensors,
    ensure_corpus_and_ple,
    hc_mix_fn,
    select_w8_moe_layers,
)
from colab_strix_h128_gsq_rco import (  # noqa: E402
    FrozenOverlayScaleLinear,
    FrozenStrixH128MoEExperts,
    _exact_tail_kl,
    _gptq_batched_lut16,
    _make_warmup_cosine_sched,
    hadamard128_pt,
    pack_sym_int_to_int32,
    quantize_moe_experts_w8_channel_h128,
    quantize_w8g32_rtn,
)

# Exact vLLM fused target name per FUSED_UNITS key (relative to `model.layers.{l}.`)
QWEN4_VLLM_UNIT_NAMES: dict[str, str] = {
    "qkv": "self_attn.qkv_proj",
    "o_proj": "self_attn.o_proj",
    "in_proj_qkvz": "linear_attn.in_proj_qkvz",
    "gdn_out": "linear_attn.out_proj",
    "shared_gu": "mlp.shared_expert.gate_up_proj",
    "shared_dn": "mlp.shared_expert.down_proj",
}

# Everything except routed `mlp.experts.*` stays BF16 in the safetensors shards
# (and the 6 dense units are overlaid at load time from `strix_overlay.safetensors`).
QWEN4_STRIX_IGNORE: list[str] = [
    "lm_head",
    "re:.*embed_tokens.*",
    "re:.*ple_embedding.*",
    "re:.*visual.*",
    "re:.*mtp.*",
    "re:.*hyper_connection.*",
    "re:.*in_proj_a.*",
    "re:.*in_proj_b.*",
    "re:.*in_proj_qkv.*",
    "re:.*in_proj_z.*",
    "re:.*linear_attn\\.out_proj.*",
    "re:.*self_attn\\..*",
    "re:.*mlp\\.gate$",
    "re:.*shared_expert.*",
    "re:.*\\.ple\\..*",
]


def _log(msg: str) -> None:
    print(f"[qwen4-h128 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _forward_qwen4_with_h128_hess(
    layer: Qwen4LayerModule,
    h_in: torch.Tensor,
    positions: torch.Tensor,
    ple_emb: torch.Tensor | None,
    H_gu: list[torch.Tensor] | None,
    H_dn: list[torch.Tensor] | None,
    exp_cnt: list[int] | None,
) -> torch.Tensor:
    """Exact Qwen4LayerModule BF16 forward that accumulates Hessians in H128 space."""
    if H_gu is None:
        return layer(h_in, positions, ple_emb=ple_emb)

    # Intercept routed MoE inside layer by temporarily wrapping experts_mod
    assert layer.bf16_gu is not None and layer.bf16_dn is not None
    bf16_gu = layer.bf16_gu
    bf16_dn = layer.bf16_dn
    E = int(bf16_gu.shape[0])

    class _H128HessCapture(nn.Module):
        def forward(self, xf: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
            flat_e = top_idx.reshape(-1)
            flat_w = top_w.reshape(-1)
            tok_all = torch.arange(xf.shape[0], device=xf.device).repeat_interleave(top_idx.shape[1])
            order = torch.argsort(flat_e, stable=False)
            e_sorted, tok_sorted, w_sorted = flat_e[order], tok_all[order], flat_w[order]
            counts = torch.bincount(e_sorted, minlength=E).tolist()
            x_sorted = xf[tok_sorted]
            out_chunks = []
            pos = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xe = x_sorted[pos : pos + cnt]
                pos += cnt
                xe_h = hadamard128_pt(xe).float()
                H_gu[e].addmm_(xe_h.t(), xe_h)
                gate_e, up_e = F.linear(xe, bf16_gu[e]).chunk(2, dim=-1)
                mid_e = F.silu(gate_e) * up_e
                mid_h = hadamard128_pt(mid_e).float()
                H_dn[e].addmm_(mid_h.t(), mid_h)
                exp_cnt[e] += cnt
                out_chunks.append(F.linear(mid_e, bf16_dn[e]))
            out_sorted = torch.cat(out_chunks, dim=0)
            routed_out = torch.zeros_like(xf)
            routed_out.index_add_(
                0, tok_sorted, (out_sorted * w_sorted.unsqueeze(-1).to(out_sorted.dtype)).to(xf.dtype)
            )
            return routed_out

    layer.experts_mod = _H128HessCapture()
    try:
        return layer(h_in, positions, ple_emb=ple_emb)
    finally:
        layer.experts_mod = None


def run_stage1_and_teacher_h128(
    stream: HFShardStream,
    cfg: dict,
    work_dir: Path,
    seqs: torch.Tensor,
    ple_embs: dict[int, torch.Tensor],
    kl_n_seqs: int,
    batch_size: int,
    expert_group_size: int,
) -> tuple[list[dict], Path]:
    dev = torch.device("cuda:0")
    n_layers = int(cfg["num_hidden_layers"])
    hc_count = int(cfg["hc_count"])
    H = int(cfg["hidden_size"])
    I_dim = int(cfg["moe_intermediate_size"])
    n_experts = int(cfg["num_experts"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))

    N, T = seqs.shape[0], seqs.shape[1] - 1
    teacher_pt = work_dir / f"teacher_top64_n{kl_n_seqs}_t{T}.pt"

    all_blocks_ready = all(
        (work_dir / f"block_{l:02d}.safetensors").is_file()
        and (work_dir / f"block_{l:02d}.json").is_file()
        for l in range(n_layers)
    )
    if all_blocks_ready and teacher_pt.is_file():
        moe_records: list[dict] = []
        for l in range(n_layers):
            rec = json.loads((work_dir / f"block_{l:02d}.json").read_text())
            moe_records.append(
                {
                    "layer": l,
                    "moe_w4_mse": float(rec["moe_w4_mse"]),
                    "moe_w4_rel_mse": float(rec["moe_w4_rel_mse"]),
                }
            )
        _log(f"Stage 1 + teacher already complete for all {n_layers} layers (reusing cache)")
        return moe_records, teacher_pt

    _log(
        f"Stage 1 + BF16 teacher (Strix H128): {n_layers}L, {N} seqs x {T} tok, "
        f"experts=W4-LUT16-g{expert_group_size}+H128, dense=100% W8g32+H128"
    )
    embed_w = stream.get_bf16("model.language_model.embed_tokens.weight", torch.device("cpu"))
    hidden_cpu = F.embedding(seqs[:, :T].long(), embed_w).repeat(1, 1, hc_count).contiguous()
    del embed_w
    positions = torch.arange(T, device=dev, dtype=torch.long)

    moe_records = []
    t_all = time.time()
    for l in range(n_layers):
        t0 = time.time()
        blk_file = work_dir / f"block_{l:02d}.safetensors"
        meta_file = work_dir / f"block_{l:02d}.json"
        need_quant = not (blk_file.is_file() and meta_file.is_file())

        layer = _load_bf16_layer(stream, l, cfg, dev)
        ltype = cfg["layer_types"][l]
        projs = _layer_projs(ltype)

        H_gu = [torch.zeros((H, H), dtype=torch.float32, device=dev) for _ in range(n_experts)] if need_quant else None
        H_dn = [torch.zeros((I_dim, I_dim), dtype=torch.float32, device=dev) for _ in range(n_experts)] if need_quant else None
        exp_cnt = [0] * n_experts if need_quant else None

        target_out_cpu = torch.empty_like(hidden_cpu)
        with torch.no_grad():
            for b0 in range(0, N, batch_size):
                b1 = min(N, b0 + batch_size)
                ple_b = ple_embs[l][b0:b1].to(dev) if l in ple_embs else None
                use_h = need_quant and b0 < kl_n_seqs
                ob = _forward_qwen4_with_h128_hess(
                    layer,
                    hidden_cpu[b0:b1].to(dev),
                    positions,
                    ple_b,
                    H_gu if use_h else None,
                    H_dn if use_h else None,
                    exp_cnt if use_h else None,
                )
                target_out_cpu[b0:b1] = ob.cpu()

        if not need_quant:
            rec = json.loads(meta_file.read_text())
            moe_records.append(
                {
                    "layer": l,
                    "moe_w4_mse": float(rec["moe_w4_mse"]),
                    "moe_w4_rel_mse": float(rec["moe_w4_rel_mse"]),
                }
            )
            hidden_cpu = target_out_cpu
            del layer
            torch.cuda.empty_cache()
            _log(f"layer {l:02d}/{n_layers} teacher forward only (reused Stage-1 block) [{time.time() - t0:.1f}s]")
            continue

        save_tensors: dict[str, torch.Tensor] = {}

        # A. Empirical Bayes Shrinkage GPTQ onto exact `MOE_LUT16_F32` in H128 space
        t_exp = time.time()
        total_cnt = sum(exp_cnt)
        H_bar_gu = None
        v_bar_dn = 1.0
        eye_dn = None
        lam_gu = 0.5 * float(H)
        lam_dn = 0.25 * float(I_dim)
        if total_cnt > 0:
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
                hg_b = torch.zeros((e1 - e0, H, H), dtype=torch.float32, device=dev)
                hd_b = torch.zeros((e1 - e0, I_dim, I_dim), dtype=torch.float32, device=dev)
            for ei in range(e0, e1):
                H_gu[ei] = None
                H_dn[ei] = None
            damp_gu = torch.tensor(
                [0.01 if exp_cnt[ei] >= H else 0.05 for ei in range(e0, e1)], dtype=torch.float32, device=dev
            ).unsqueeze(1)
            damp_dn = torch.tensor(
                [0.01 if exp_cnt[ei] >= I_dim else 0.05 for ei in range(e0, e1)], dtype=torch.float32, device=dev
            ).unsqueeze(1)
            w_gu_rot = hadamard128_pt(layer.bf16_gu[e0:e1].float())
            w_dn_rot = hadamard128_pt(layer.bf16_dn[e0:e1].float())
            q_gu, s_gu = _gptq_batched_lut16(
                w_gu_rot, hg_b, group_size=expert_group_size, damp=0.01, per_expert_damp=damp_gu
            )
            q_dn, s_dn = _gptq_batched_lut16(
                w_dn_rot, hd_b, group_size=expert_group_size, damp=0.01, per_expert_damp=damp_dn
            )
            del w_gu_rot, w_dn_rot, hg_b, hd_b, damp_gu, damp_dn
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
        del H_gu, H_dn, H_bar_gu, eye_dn, gu_p_list, gu_s_list, dn_p_list, dn_s_list
        layer.bf16_gu = None
        layer.bf16_dn = None
        torch.cuda.empty_cache()
        exp_sec = time.time() - t_exp

        # Measure variance-normalized MoE LUT16+H128 relative MSE for RCO W8 layer selection
        layer.experts_mod = FrozenStrixH128MoEExperts(
            save_tensors["experts.gu_packed"].to(dev),
            save_tensors["experts.gu_scale"].to(dev),
            save_tensors["experts.dn_packed"].to(dev),
            save_tensors["experts.dn_scale"].to(dev),
            act_fn=F.silu,
            group_size=expert_group_size,
            is_w8=False,
        )
        n_eval_m = min(batch_size, N)
        with torch.no_grad():
            tb_m = target_out_cpu[:n_eval_m].to(dev)
            ple_m = ple_embs[l][:n_eval_m].to(dev) if l in ple_embs else None
            ob_m = layer(hidden_cpu[:n_eval_m].to(dev), positions, ple_emb=ple_m)
            tb_var_m = max(float(tb_m.float().var().item()), 1e-12)
            moe_w4_mse = float(F.mse_loss(ob_m.float(), tb_m.float()).item())
            moe_w4_rel_mse = moe_w4_mse / tb_var_m
            del tb_m, ob_m
        moe_records.append({"layer": l, "moe_w4_mse": moe_w4_mse, "moe_w4_rel_mse": moe_w4_rel_mse})

        # B. 100% W8g32 + H128 dense projections (for baked `strix_overlay.safetensors`)
        with torch.no_grad():
            for p in projs:
                w_p = layer.get_proj(p).weight.detach().to(torch.bfloat16)
                wq8, sq8 = quantize_w8g32_rtn(w_p, hadamard128=True)
                save_tensors[f"{p}.ov_w8_w"] = wq8.cpu()
                save_tensors[f"{p}.ov_w8_s"] = sq8.cpu()

        _safe_save_safetensors(save_tensors, blk_file, stream.cache_dir)
        meta_file.write_text(
            json.dumps(
                {
                    "layer": l,
                    "ltype": ltype,
                    "moe_w4_mse": moe_w4_mse,
                    "moe_w4_rel_mse": moe_w4_rel_mse,
                },
                indent=2,
            )
        )
        _log(
            f"layer {l:02d}/{n_layers} dense=100% W8g32+H128 | "
            f"MoE LUT16-g{expert_group_size}+H128 {n_experts}E {exp_stat_str} "
            f"moe_rel={moe_w4_rel_mse:.6f} ({exp_sec:.1f}s) "
            f"[{time.time() - t0:.1f}s, total {time.time() - t_all:.0f}s]"
        )
        hidden_cpu = target_out_cpu
        del layer, save_tensors
        torch.cuda.empty_cache()

    if not teacher_pt.is_file():
        _log(f"computing exact BF16 teacher top-64 logprobs ({N} x {T})...")
        fm_norm = stream.get_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", dev)
        fm_down = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev)
        fm_up = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev)
        lm_head_w = stream.get_bf16("lm_head.weight", dev)
        top_ids = torch.empty((N, T, 64), dtype=torch.int32)
        top_lp = torch.empty((N, T, 64), dtype=torch.float16)
        with torch.no_grad():
            for i in range(N):
                h_i = hidden_cpu[i : i + 1].to(dev)
                sh, _ = hc_mix_fn(h_i, fm_norm, fm_down, fm_up, None, hc_count=hc_count, eps=eps)
                logits = F.linear(sh.squeeze(0), lm_head_w).float()
                lp = F.log_softmax(logits, dim=-1)
                vals, idxs = torch.topk(lp, 64, dim=-1)
                top_ids[i] = idxs.to(torch.int32).cpu()
                top_lp[i] = vals.to(torch.float16).cpu()
        torch.save({"top_ids": top_ids, "top_lp": top_lp, "seqs": seqs[:, :T].clone()}, teacher_pt)
        del fm_norm, fm_down, fm_up, lm_head_w
        torch.cuda.empty_cache()
        _log(f"saved BF16 teacher cache -> {teacher_pt}")

    del hidden_cpu
    gc.collect()
    return moe_records, teacher_pt


def build_qwen4_w8_h128_moe_blocks(
    stream: HFShardStream,
    work_dir: Path,
    w8_moe_layers: set[int],
) -> None:
    if not w8_moe_layers:
        return
    dev = torch.device("cuda:0")
    lp = "model.language_model.layers"
    for l in sorted(w8_moe_layers):
        w8_file = work_dir / f"block_{l:02d}_w8exp.safetensors"
        if w8_file.is_file():
            continue
        t0 = time.time()
        bf16_gu = stream.get_bf16(f"{lp}.{l}.mlp.experts.gate_up_proj", torch.device("cpu"))
        bf16_dn = stream.get_bf16(f"{lp}.{l}.mlp.experts.down_proj", torch.device("cpu"))
        q13, s13, q2, s2 = quantize_moe_experts_w8_channel_h128(bf16_gu, bf16_dn, dev)
        _safe_save_safetensors({"w13_q": q13, "s13": s13, "w2_q": q2, "s2": s2}, w8_file, stream.cache_dir)
        del bf16_gu, bf16_dn, q13, s13, q2, s2
        torch.cuda.empty_cache()
        _log(f"built per-channel INT8+H128 RCO experts for MoE layer {l:02d} ({time.time() - t0:.1f}s)")


def run_stage3_kl_qad_h128(
    stream: HFShardStream,
    cfg: dict,
    work_dir: Path,
    teacher_pt: Path,
    ple_embs: dict[int, torch.Tensor],
    w8_moe_layers: set[int],
    expert_group_size: int,
    kl_n_seqs: int,
    kl_steps: int,
    kl_lr: float,
    kl_batch_size: int,
    stage3_multi_gpu: str = "auto",
) -> dict:
    ckpt_pt = work_dir / "stage3_h128_kl_qad.pt"
    if ckpt_pt.is_file():
        ck = torch.load(ckpt_pt, map_location="cpu", weights_only=False)
        if ck.get("done"):
            _log(f"Stage 3 already complete (best_kl={ck['best_kl']:.5f}, top1={ck['best_top1']*100:.2f}%)")
            return ck

    td = torch.load(teacher_pt, map_location="cpu", weights_only=True)
    top_ids, top_lp, seqs = td["top_ids"], td["top_lp"], td["seqs"]
    n_total, T = int(seqs.shape[0]), int(seqs.shape[1])
    n_layers = int(cfg["num_hidden_layers"])
    hc_count = int(cfg["hc_count"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))

    n_gpus = torch.cuda.device_count()
    use_multi = (stage3_multi_gpu == "on") or (stage3_multi_gpu == "auto" and n_gpus >= 2)
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if (use_multi and n_gpus >= 2) else dev0
    split_l = min(n_layers - 1, n_layers // 2 + 2) if dev1 != dev0 else n_layers

    _log(
        f"Stage 3 KL-QAD (Strix H128): {n_layers}L (L0..{split_l-1}->cuda:0, L{split_l}..{n_layers-1}+head->{dev1}), "
        f"steps={kl_steps}, lr={kl_lr}, micro_batch={kl_batch_size}"
    )

    embed_w_cpu = stream.get_bf16("model.language_model.embed_tokens.weight", torch.device("cpu"))
    with torch.cuda.device(dev0):
        pos0 = torch.arange(T, device=dev0, dtype=torch.long)
    with torch.cuda.device(dev1):
        pos1 = torch.arange(T, device=dev1, dtype=torch.long) if dev1 != dev0 else pos0
        fm_norm = nn.Parameter(
            stream.get_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", dev1).float()
        )
        fm_down = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev1)
        fm_up = stream.get_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev1)
        lm_head_w = stream.get_bf16("lm_head.weight", dev1)

    layers = nn.ModuleList()
    dense_mods: dict[tuple[int, str], FrozenOverlayScaleLinear] = {}
    exp_mods: dict[int, FrozenStrixH128MoEExperts] = {}
    norm_map: dict[str, nn.Parameter] = {"model.language_model.hyper_connection_mixer.hc_norm.weight": fm_norm}
    scale_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = [fm_norm]

    for l in range(n_layers):
        ldev = dev0 if l < split_l else dev1
        ltype = cfg["layer_types"][l]
        with torch.cuda.device(ldev):
            ple_t = _load_ple_tensors(stream, l, ldev) if (l + 1) in set(cfg["ple_layer_ids"]) else None
            lay = Qwen4LayerModule(l, cfg, ltype, ple_t=ple_t).to(ldev)
            lay.load_fixed_from_stream(stream, ldev)

            bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
            for p in _layer_projs(ltype):
                fm = FrozenOverlayScaleLinear(
                    "w8g32",
                    bt[f"{p}.ov_w8_w"].to(ldev),
                    bt[f"{p}.ov_w8_s"].to(ldev),
                    bias=None,
                    hadamard128=True,
                )
                lay.set_proj(p, fm)
                dense_mods[(l, p)] = fm
                scale_params.append(fm.s_delta)

            is_w8 = l in w8_moe_layers and (work_dir / f"block_{l:02d}_w8exp.safetensors").is_file()
            if is_w8:
                wt = load_file(str(work_dir / f"block_{l:02d}_w8exp.safetensors"), device="cpu")
                em = FrozenStrixH128MoEExperts(
                    wt["w13_q"].to(ldev),
                    wt["s13"].to(ldev),
                    wt["w2_q"].to(ldev),
                    wt["s2"].to(ldev),
                    act_fn=F.silu,
                    group_size=expert_group_size,
                    is_w8=True,
                )
                del wt
                scale_params.extend([em.d_row13, em.d_row2])
            else:
                em = FrozenStrixH128MoEExperts(
                    bt["experts.gu_packed"].to(ldev),
                    bt["experts.gu_scale"].to(ldev),
                    bt["experts.dn_packed"].to(ldev),
                    bt["experts.dn_scale"].to(ldev),
                    act_fn=F.silu,
                    group_size=expert_group_size,
                    is_w8=False,
                )
                scale_params.extend([em.d_row13, em.d_col13, em.d_row2, em.d_col2])
            lay.experts_mod = em
            exp_mods[l] = em
            del bt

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
                norm_params.append(p_n)
                norm_map[full_k] = p_n
            layers.append(lay)

    trainable = scale_params + norm_params
    gc.collect()
    for d in sorted({dev0.index, dev1.index}):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()

    bs_kl = max(1, min(int(kl_batch_size), 8))
    grad_accum = max(1, 8 // bs_kl)
    use_1f1b = bool(dev1 != dev0 and grad_accum >= 2)
    vram_str = ", ".join(
        f"cuda:{d}={torch.cuda.memory_allocated(d) / 1024**3:.1f} GiB"
        for d in sorted({dev0.index, dev1.index})
    )
    _log(
        f"student ready: {vram_str}, {sum(p.numel() for p in trainable) / 1e6:.2f}M trainable params "
        f"| micro_batch={bs_kl}, grad_accum={grad_accum}, 1f1b={use_1f1b}"
    )

    from torch.utils.checkpoint import checkpoint

    def _compute_kl_from_h(h_out: torch.Tensor, ids_b: torch.Tensor, lp_b: torch.Tensor) -> tuple[torch.Tensor, float]:
        with torch.cuda.device(dev1):
            sample_h, _ = hc_mix_fn(h_out, fm_norm, fm_down, fm_up, None, hc_count=hc_count, eps=eps)
            B_kl = int(sample_h.shape[0])
            sh_flat = sample_h.reshape(B_kl * T, -1)
            ids_f = ids_b.reshape(B_kl * T, -1).long()
            lp_f = lp_b.reshape(B_kl * T, -1).float()
            kl_sum = None
            hit = 0
            chunk = 128
            for c0 in range(0, B_kl * T, chunk):
                c1 = min(B_kl * T, c0 + chunk)
                hc_c = sh_flat[c0:c1]

                def _chunk_fn(x_in: torch.Tensor, _i=ids_f[c0:c1], _p=lp_f[c0:c1]):
                    logits = F.linear(x_in, lm_head_w).float()
                    kl_v = _exact_tail_kl(logits, _i, _p).sum()
                    t1_v = (logits.argmax(dim=-1) == _i[:, 0]).sum().detach()
                    return kl_v, t1_v

                if torch.is_grad_enabled() and hc_c.requires_grad:
                    kc, tc = checkpoint(_chunk_fn, hc_c, use_reentrant=False)
                else:
                    kc, tc = _chunk_fn(hc_c)
                kl_sum = kc if kl_sum is None else (kl_sum + kc)
                hit += int(tc.item())
            return kl_sum / float(B_kl * T), hit / float(B_kl * T)

    def _g0_fwd(idx_list: list[int], grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.cuda.device(dev0):
            e = F.embedding(seqs[idx_list, :T].long(), embed_w_cpu).to(dev0)
            h = e.repeat(1, 1, hc_count)
            for l in range(split_l):
                lay = layers[l]
                ple_b = ple_embs[l][idx_list].to(dev0) if l in ple_embs else None
                if grad:
                    h = checkpoint(lambda x, _l=lay, _p=ple_b: _l(x, pos0, ple_emb=_p), h, use_reentrant=False)
                else:
                    h = lay(h, pos0, ple_emb=ple_b)
            return h, (h.detach().to(dev1) if dev1 != dev0 else h)

    def _g1_fwd_bwd(h1_in: torch.Tensor, idx_list: list[int], grad_scale: float) -> tuple[torch.Tensor, float]:
        with torch.cuda.device(dev1):
            h_leaf = h1_in.detach().requires_grad_(True)
            h = h_leaf
            for l in range(split_l, n_layers):
                lay = layers[l]
                ple_b = ple_embs[l][idx_list].to(dev1) if l in ple_embs else None
                h = checkpoint(lambda x, _l=lay, _p=ple_b: _l(x, pos1, ple_emb=_p), h, use_reentrant=False)
            kl, _ = _compute_kl_from_h(h, top_ids[idx_list].to(dev1), top_lp[idx_list].to(dev1))
            (kl / grad_scale).backward()
            return h_leaf.grad.detach().to(dev0), float(kl.item())

    def _g0_bwd(h0_out: torch.Tensor, g0: torch.Tensor) -> None:
        with torch.cuda.device(dev0):
            h0_out.backward(g0)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        kls, t1s, cnts = 0.0, 0.0, 0
        for i0 in range(kl_n_seqs, n_total, bs_kl):
            idxs = list(range(i0, min(n_total, i0 + bs_kl)))
            _, h1 = _g0_fwd(idxs, grad=False)
            with torch.cuda.device(dev1):
                h = h1
                for l in range(split_l, n_layers):
                    ple_b = ple_embs[l][idxs].to(dev1) if l in ple_embs else None
                    h = layers[l](h, pos1, ple_emb=ple_b)
                kl, t1 = _compute_kl_from_h(h, top_ids[idxs].to(dev1), top_lp[idxs].to(dev1))
            w_b = len(idxs)
            kls += float(kl.item()) * w_b
            t1s += t1 * w_b
            cnts += w_b
        return kls / max(cnts, 1), t1s / max(cnts, 1)

    def _snapshot() -> dict:
        return {
            "dense_scales": {
                f"{l}:{p}": m.export_packed()[1].cpu().clone() for (l, p), m in dense_mods.items()
            },
            "expert_scales": {
                l: tuple(t.cpu().clone() for t in m.export_scales()) for l, m in exp_mods.items()
            },
            "norms": {k: p.detach().to(torch.bfloat16).cpu().clone() for k, p in norm_map.items()},
        }

    best_kl, best_top1 = _eval_val()
    _log(f"pre-KL-QAD val: top64_tail_kl={best_kl:.5f}, top1={best_top1*100:.2f}%")
    if not math.isfinite(best_kl):
        raise RuntimeError(f"Non-finite pre-KL-QAD validation KL: {best_kl}")
    best_snap = _snapshot()

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": kl_lr, "weight_decay": 1e-4},
            {"params": norm_params, "lr": kl_lr * 0.3, "weight_decay": 0.0},
        ],
        foreach=True,
    )
    sched = _make_warmup_cosine_sched(opt, max(kl_steps, 1), warmup_steps=10, min_ratio=0.05)

    pool = ThreadPoolExecutor(max_workers=2) if use_1f1b else None
    t_win = time.time()
    try:
        for step in range(1, kl_steps + 1):
            opt.zero_grad(set_to_none=True)
            mb_idxs = [torch.randint(0, kl_n_seqs, (bs_kl,)).tolist() for _ in range(grad_accum)]
            tr_kl = 0.0
            if pool is not None:
                cur_h0, cur_h1 = _g0_fwd(mb_idxs[0], grad=True)
                prev_h0: torch.Tensor | None = None
                prev_g0: torch.Tensor | None = None
                for mb in range(grad_accum):
                    fut_g1 = pool.submit(_g1_fwd_bwd, cur_h1, mb_idxs[mb], float(grad_accum))
                    if prev_h0 is not None:
                        ph0, pg0 = prev_h0, prev_g0
                        prev_h0 = prev_g0 = None
                        _g0_bwd(ph0, pg0)
                        del ph0, pg0
                    nxt_h0 = nxt_h1 = None
                    if mb + 1 < grad_accum:
                        nxt_h0, nxt_h1 = _g0_fwd(mb_idxs[mb + 1], grad=True)
                    g0, mb_kl = fut_g1.result()
                    tr_kl += mb_kl / grad_accum
                    prev_h0, prev_g0 = cur_h0, g0
                    cur_h0, cur_h1 = nxt_h0, nxt_h1
                if prev_h0 is not None:
                    _g0_bwd(prev_h0, prev_g0)
                    del prev_h0, prev_g0
            else:
                for idxs in mb_idxs:
                    h0_out, h1_in = _g0_fwd(idxs, grad=True)
                    if dev1 != dev0:
                        g0, mb_kl = _g1_fwd_bwd(h1_in, idxs, float(grad_accum))
                        _g0_bwd(h0_out, g0)
                    else:
                        h = h0_out
                        for l in range(split_l, n_layers):
                            ple_b = ple_embs[l][idxs].to(dev0) if l in ple_embs else None
                            h = checkpoint(lambda x, _l=layers[l], _p=ple_b: _l(x, pos0, ple_emb=_p), h, use_reentrant=False)
                        kl, _ = _compute_kl_from_h(h, top_ids[idxs].to(dev0), top_lp[idxs].to(dev0))
                        (kl / float(grad_accum)).backward()
                        mb_kl = float(kl.item())
                    tr_kl += mb_kl / grad_accum

            _clip_grad_norm_multidev(trainable, 0.5)
            opt.step()
            sched.step()

            if step % 10 == 0 or step == kl_steps:
                v_kl, v_top1 = _eval_val()
                sps = (time.time() - t_win) / (10 if step % 10 == 0 else max(1, step % 10))
                t_win = time.time()
                mark = ""
                if v_kl < best_kl:
                    best_kl, best_top1 = v_kl, v_top1
                    best_snap = _snapshot()
                    mark = " *BEST*"
                _log(
                    f"KL-QAD step {step:3d}/{kl_steps} ({sps:.1f}s/step): "
                    f"train_kl={tr_kl:.5f}, val_kl={v_kl:.5f}, val_top1={v_top1*100:.2f}%{mark}"
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    result = {"done": True, "best_kl": best_kl, "best_top1": best_top1, **best_snap}
    torch.save(result, ckpt_pt)
    del layers, dense_mods, exp_mods, opt, sched
    gc.collect()
    for d in sorted({dev0.index, dev1.index}):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()
    return result


def build_qwen4_strix_h128_quant_config(
    w8_moe_layers: set[int],
    expert_group_size: int,
) -> dict:
    """Exact `compressed-tensors` mixed-precision schema matching `Qwen4-35B-A3B-Strix-Mixed16`."""
    config_groups: dict[str, dict] = {}
    if w8_moe_layers:
        pat = "|".join(str(l) for l in sorted(w8_moe_layers))
        config_groups["group_0"] = {
            "format": "int-quantized",
            "input_activations": {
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
            },
            "output_activations": None,
            "targets": [f"re:.*\\.layers\\.({pat})\\.mlp\\.experts\\..*"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": None,
                "num_bits": 8,
                "observer": "mse",
                "observer_kwargs": {},
                "scale_dtype": None,
                "strategy": "channel",
                "symmetric": True,
                "type": "int",
                "zp_dtype": None,
            },
        }
    g_w4 = "group_1" if w8_moe_layers else "group_0"
    config_groups[g_w4] = {
        "format": "pack-quantized",
        "input_activations": None,
        "output_activations": None,
        "targets": ["Linear"],
        "weights": {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": expert_group_size,
            "num_bits": 4,
            "observer": "mse",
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
        "format": "mixed-precision" if w8_moe_layers else "pack-quantized",
        "global_compression_ratio": None,
        "ignore": list(QWEN4_STRIX_IGNORE),
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.16.0",
    }


def export_qwen4_strix_h128_checkpoint(
    stream: HFShardStream,
    work_dir: Path,
    out_dir: Path,
    w8_moe_layers: set[int],
    stage3_data: dict | None,
    ple_amax: float,
    expert_group_size: int,
    fp8_ple: bool = True,
    mtp_overlay: str = "",
    max_shard_bytes: int = 4_500_000_000,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_raw = json.loads((stream.meta_dir / "config.json").read_text())
    text_cfg = cfg_raw["text_config"]
    n_layers = int(text_cfg["num_hidden_layers"])
    lp = "model.language_model.layers"

    dense_scales = stage3_data.get("dense_scales", {}) if stage3_data else {}
    expert_scales = stage3_data.get("expert_scales", {}) if stage3_data else {}
    export_norms = stage3_data.get("norms", {}) if stage3_data else {}
    mtp_replace = _load_mtp_overlay(mtp_overlay, stream.cache_dir)

    expert_key_drop = {
        f"{lp}.{l}.mlp.experts.{w}"
        for l in range(n_layers)
        for w in ("gate_up_proj", "down_proj")
    }

    ple_scale_bf16 = torch.tensor([max(ple_amax, 1e-6) / 448.0], dtype=torch.bfloat16) if fp8_ple else None
    ple_scale_f32 = float(ple_scale_bf16.float().item()) if ple_scale_bf16 is not None else 1.0
    emitted_ple_scale = False

    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_names: list[str] = []
    weight_map: dict[str, str] = {}
    total_bytes = 0

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes
        if not cur_shard:
            return
        sname = f"model-part-{len(shard_names) + 1:05d}.safetensors"
        shard_names.append(sname)
        for k in cur_shard:
            weight_map[k] = sname
        save_file(cur_shard, str(out_dir / sname), metadata={"format": "pt"})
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

    # 1. Stream source shards (norms, MTP, FP8 PLE, vision, embed, lm_head, BF16 dense fallbacks)
    for sf_name in sorted(stream.shard_to_keys):
        for k in stream.shard_to_keys[sf_name]:
            if k in expert_key_drop:
                continue
            if k in export_norms:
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

    # 2. Stream routed MoE experts (37L W4-LUT16-H128 + 3L per-channel INT8-H128)
    #    AND assemble baked `strix_overlay.safetensors` (100% W8g32+H128 fused dense linears)
    ov_tensors: dict[str, torch.Tensor] = {}
    ov_manifest: dict[str, dict] = {}

    for l in range(n_layers):
        bt = load_file(str(work_dir / f"block_{l:02d}.safetensors"), device="cpu")
        ltype = text_cfg["layer_types"][l]
        present_projs = set(_layer_projs(ltype))

        # Assemble fused dense units into `strix_overlay.safetensors`
        for uname, uprojs in FUSED_UNITS.items():
            ps = [p for p in uprojs if p in present_projs and f"{p}.ov_w8_w" in bt]
            if not ps:
                continue
            ws_u8 = [bt[f"{p}.ov_w8_w"] for p in ps]
            ss_bf = [
                dense_scales[f"{l}:{p}"].to(torch.bfloat16) if f"{l}:{p}" in dense_scales else bt[f"{p}.ov_w8_s"]
                for p in ps
            ]
            w_cat = torch.cat(ws_u8, dim=0).contiguous()
            s_cat = torch.cat(ss_bf, dim=0).contiguous()
            vkey = f"model.layers.{l}.{QWEN4_VLLM_UNIT_NAMES[uname]}"
            ov_tensors[f"{vkey}.weight"] = w_cat
            ov_tensors[f"{vkey}.weight_scale"] = s_cat
            ov_manifest[vkey] = {
                "format": "w8g32",
                "group_size": GROUP_SIZE,
                "shape": [int(w_cat.shape[0]), int(w_cat.shape[1])],
                "hadamard128": True,
            }

        # Emit routed experts
        is_w8 = l in w8_moe_layers and (work_dir / f"block_{l:02d}_w8exp.safetensors").is_file()
        if is_w8:
            wt = load_file(str(work_dir / f"block_{l:02d}_w8exp.safetensors"), device="cpu")
            w13_q, w2_q = wt["w13_q"], wt["w2_q"]
            s13, s2 = expert_scales[l] if l in expert_scales else (wt["s13"], wt["s2"])
            E = int(w13_q.shape[0])
            half_i = int(w13_q.shape[1]) // 2
            for ei in range(E):
                base_e = f"{lp}.{l}.mlp.experts.{ei}"
                _add(f"{base_e}.gate_proj.weight", w13_q[ei, :half_i].clone().contiguous())
                _add(f"{base_e}.gate_proj.weight_scale", s13[ei, :half_i].to(torch.float32).clone().contiguous())
                _add(f"{base_e}.up_proj.weight", w13_q[ei, half_i:].clone().contiguous())
                _add(f"{base_e}.up_proj.weight_scale", s13[ei, half_i:].to(torch.float32).clone().contiguous())
                _add(f"{base_e}.down_proj.weight", w2_q[ei].clone().contiguous())
                _add(f"{base_e}.down_proj.weight_scale", s2[ei].to(torch.float32).clone().contiguous())
            del wt
        else:
            gu_p, dn_p = bt["experts.gu_packed"], bt["experts.dn_packed"]
            gu_s, dn_s = expert_scales[l] if l in expert_scales else (bt["experts.gu_scale"], bt["experts.dn_scale"])
            E = int(gu_p.shape[0])
            half_i = int(gu_p.shape[1]) // 2
            H_in = int(gu_p.shape[2]) * 8
            H_out = int(dn_p.shape[1])
            I_in = int(dn_p.shape[2]) * 8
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
        del bt

    _flush()

    # Rename shards to model-00001-of-NNNNN.safetensors
    n_shards = len(shard_names)
    rename_map = {}
    for idx, old_name in enumerate(shard_names, start=1):
        new_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        (out_dir / old_name).rename(out_dir / new_name)
        rename_map[old_name] = new_name
    weight_map = {k: rename_map[v] for k, v in weight_map.items()}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2)
    )

    # Write baked `strix_overlay.safetensors`
    ov_path = out_dir / "strix_overlay.safetensors"
    save_file(
        ov_tensors,
        str(ov_path),
        metadata={
            "strix_overlay_version": "1",
            "format": "strix_overlay_v1",
            "hadamard128": "true",
            "manifest": json.dumps(ov_manifest),
        },
    )

    # Copy tokenizer / metadata files (skip README.md, config.json, safetensors)
    for fp in stream.meta_dir.iterdir():
        if not fp.is_file():
            continue
        if fp.name in ("config.json", "model.safetensors.index.json", "README.md"):
            continue
        if fp.suffix == ".safetensors" or fp.name.startswith("."):
            continue
        shutil.copy2(str(fp), str(out_dir / fp.name))

    # Write updated config.json with Strix H128 + LUT16 flags + mixed-precision quant config
    cfg_raw["strix_expert_hadamard"] = 128
    cfg_raw["strix_w4_lut"] = "lut16"
    cfg_raw["text_config"]["strix_expert_hadamard"] = 128
    cfg_raw["text_config"]["strix_w4_lut"] = "lut16"
    if fp8_ple:
        cfg_raw["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg_raw["quantization_config"] = build_qwen4_strix_h128_quant_config(w8_moe_layers, expert_group_size)
    (out_dir / "config.json").write_text(json.dumps(cfg_raw, indent=2))

    _log(
        f"Exported standalone {out_dir}: {n_shards} shards ({total_bytes / 1024**3:.2f} GiB) + "
        f"baked strix_overlay.safetensors ({len(ov_manifest)} W8+H128 dense units, "
        f"{ov_path.stat().st_size / 1024**3:.2f} GiB)"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Local BF16 Qwen4-35B-A3B directory")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--kl-n-seqs", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--expert-group-size", type=int, default=16)
    p.add_argument("--moe-w8-layers", type=int, default=3)
    p.add_argument("--kl-steps", type=int, default=160)
    p.add_argument("--kl-lr", type=float, default=1e-4)
    p.add_argument("--kl-batch-size", type=int, default=2)
    p.add_argument("--stage3-multi-gpu", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--mtp-overlay", default="", help="Local path to qwen4-mtp-d5.safetensors")
    p.add_argument("--cache-dir", default="", help="Optional shared HF shard cache dir (defaults to <work-dir>/_cache)")
    p.add_argument("--max-cache-gb", type=float, default=95.0, help="LRU local SSD budget for streamed BF16 shards")
    p.add_argument("--no-fp8-ple", action="store_true")
    p.add_argument("--skip-kl", action="store_true")
    args = p.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)

    cache_dir = Path(args.cache_dir) if args.cache_dir else (work_dir / "_cache")
    stream = HFShardStream(args.model, cache_dir=cache_dir, max_cache_gb=args.max_cache_gb)
    cfg = json.loads((stream.meta_dir / "config.json").read_text())["text_config"]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(stream.meta_dir), trust_remote_code=True)
    n_total = args.kl_n_seqs + 16
    seqs, ple_embs, ple_amax = ensure_corpus_and_ple(stream, cfg, work_dir, tokenizer, n_total, args.seq_len)

    moe_recs, teacher_pt = run_stage1_and_teacher_h128(
        stream=stream,
        cfg=cfg,
        work_dir=work_dir,
        seqs=seqs,
        ple_embs=ple_embs,
        kl_n_seqs=args.kl_n_seqs,
        batch_size=args.batch_size,
        expert_group_size=args.expert_group_size,
    )
    w8_moe_layers = select_w8_moe_layers(moe_recs, args.moe_w8_layers)
    _log(f"Stage 2 RCO per-channel INT8+H128 MoE layers: {sorted(w8_moe_layers)}")
    build_qwen4_w8_h128_moe_blocks(stream, work_dir, w8_moe_layers)

    stage3_data = None
    if not args.skip_kl and args.kl_steps > 0:
        stage3_data = run_stage3_kl_qad_h128(
            stream=stream,
            cfg=cfg,
            work_dir=work_dir,
            teacher_pt=teacher_pt,
            ple_embs=ple_embs,
            w8_moe_layers=w8_moe_layers,
            expert_group_size=args.expert_group_size,
            kl_n_seqs=args.kl_n_seqs,
            kl_steps=args.kl_steps,
            kl_lr=args.kl_lr,
            kl_batch_size=args.kl_batch_size,
            stage3_multi_gpu=args.stage3_multi_gpu,
        )

    export_qwen4_strix_h128_checkpoint(
        stream=stream,
        work_dir=work_dir,
        out_dir=out_dir,
        w8_moe_layers=w8_moe_layers,
        stage3_data=stage3_data,
        ple_amax=ple_amax,
        expert_group_size=args.expert_group_size,
        fp8_ple=not args.no_fp8_ple,
        mtp_overlay=args.mtp_overlay,
    )
    stream.close()
    _log(f"=== ALL DONE: {out_dir} ===")


if __name__ == "__main__":
    main()
