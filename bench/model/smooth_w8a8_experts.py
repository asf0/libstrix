# SPDX-License-Identifier: GPL-3.0-only
"""Calibrated W8A8 quantization of one MoE layer's routed experts, all experts
batched (quant_w8a8.py --calib).

Per expert, per-output-channel symmetric int8 (q = clamp(round(w / s), -127,
127)); the scale s = absmax / 127 times the clip ratio (of CLIP_RATIOS) with
the least squared error over the row, rounded up to bf16, so no weight clips
past the chosen ratio. Activations are dynamic per-token int8 at run time, so
when h_scale the clip search is weighted by the diagonal of the input second
moment H = mean(x x^T) of the calibration tokens routed to the expert, shrunk
toward the token-weighted global mean with shrink_k (a cold expert leans on
the global diagonal). The SwiGLU up / down pair is first refolded by the
per-channel SmoothQuant scales of the search below: for each alpha the down
would be scaled by s = (act_amax ** alpha / w2_col_amax ** (1 - alpha),
normalized by its median and clamped), the folded pair is int8-quantized per
channel (the down search weighted by the folded activation energy
(act_rms / s) ** 2 when h_scale) and the exact W8A8 forward error (dynamic
per-token activation int8, up to sample_per_expert routed tokens) picks the
best alpha per expert; experts without tokens keep s = 1. The gate_up up rows
are divided by s and the down input channels multiplied by s, so the folding
itself is exact. Experts that saw no tokens fall back to the global diagonal
(and the unweighted MSE when it is all zero)."""

import torch

CLIP_RATIOS = tuple(1.0 - 0.02 * i for i in range(11))  # 1.0 .. 0.80


def _round_up_bf16(s: torch.Tensor) -> torch.Tensor:
    """Smallest bf16 >= s (s > 0), so no weight clips past the chosen ratio."""
    b = s.to(torch.bfloat16)
    low = b.float() < s
    bits = b.view(torch.int16)
    bits = torch.where(low, bits + 1, bits)
    return bits.view(torch.bfloat16)


def _quant_channel_weighted(w: torch.Tensor,
                            h_diag: torch.Tensor | None = None
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric int8 with a squared-error clip search.

    w fp32 [..., N, K] (2-D promoted to 3-D and squeezed back), h_diag
    [..., 1, K] (non-negative) weights the squared error per channel;
    zero-energy channels fall back to the unweighted MSE. Returns
    (q int8 [..., N, K] in -127..127, s bf16 [..., N, 1]); rows whose original
    absmax was 0 get q = 0 and s = 1."""
    squeeze = w.dim() == 2
    if squeeze:
        w = w.unsqueeze(0)
    w = w.float()
    if not torch.isfinite(w).all():
        raise ValueError("non-finite weight")
    amax_orig = w.abs().amax(dim=2, keepdim=True)
    zero = amax_orig == 0
    amax = torch.where(zero, torch.ones_like(amax_orig), amax_orig)
    weight = None
    if h_diag is not None:
        weight = h_diag.clamp_min(0.0)
        dead = weight.sum(dim=2, keepdim=True) == 0
        weight = torch.where(dead, torch.ones_like(weight), weight)
    best_err = best_s = None
    for r in CLIP_RATIOS:
        s = _round_up_bf16(amax * (r / 127.0))
        sf = s.float()
        err = (w / sf).round_().clamp_(-127, 127).mul_(sf).sub_(w).square_()
        if weight is not None:
            err = err * weight
        err = err.sum(dim=2, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    sf = best_s.float()
    q = (w / sf).round_().clamp_(-127, 127).to(torch.int8)
    q[zero.expand_as(q)] = 0
    best_s = torch.where(zero, torch.ones_like(best_s), best_s)
    if squeeze:
        q, best_s = q.squeeze(0), best_s.squeeze(0)
    return q, best_s


def layer(w13: torch.Tensor, w2: torch.Tensor, x: torch.Tensor, ids: torch.Tensor,
          device: str = "cuda", shrink_k: float = 128.0, smooth: bool = True,
          h_scale: bool = True,
          alphas: tuple[float, ...] = (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9),
          clamp: tuple[float, float] = (0.125, 8.0),
          sample_per_expert: int = 256,
          hadamard: int = 0):
    """One MoE layer. w13 bf16 [E, 2I, H] (gate rows first), w2 bf16 [E, H, I],
    x bf16 [T, H] (CPU), ids int [T, top_k] (CPU).

    hadamard=128 applies a 128-pt orthogonal Hadamard rotation to inputs and
    weights (skipping SwiGLU diagonal folding).

    Returns q13 int8 [E, 2I, H], s13 bf16 [E, 2I, 1], q2 int8 [E, H, I],
    s2 bf16 [E, H, 1] (all CPU), per-expert token counts and a stats dict
    (gate_up / down relative errors of the exact W8A8 simulation against the
    original weights, the mean smoothing alpha, token counts)."""
    if hadamard not in (0, 128):
        raise ValueError(f"hadamard must be 0 or 128, got {hadamard}")
    e, n2i, hdim = w13.shape
    inter = n2i // 2
    flat = ids.reshape(-1).long()
    tok = torch.arange(ids.size(0)).repeat_interleave(ids.size(1))
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=e)
    starts = torch.cumsum(counts, 0) - counts
    xs = x.to(device)
    w13_orig = w13.to(device).float()
    w2_orig = w2.to(device).float()
    h128 = None
    if hadamard == 128:
        from gptq_experts import apply_h128, make_hadamard

        h128 = make_hadamard(128, device=device, dtype=torch.float32)
        xs_work = apply_h128(xs.float(), h128).to(torch.bfloat16)
        w13_rot = apply_h128(w13_orig, h128)
        w2_rot = apply_h128(w2_orig, h128)
    else:
        xs_work = xs
        w13_rot = w13_orig
        w2_rot = w2_orig
    total_tokens = int(counts.sum().item())
    # Pass 1: the input second-moment diagonal and the SwiGLU activation
    # statistics of every active expert (all its routed tokens).
    h13_diag = torch.zeros(e, hdim, device=device)
    h13_diag_sum = torch.zeros(hdim, device=device)
    act_rms = torch.zeros(e, inter, device=device)
    act_amax = torch.zeros(e, inter, device=device)
    for ex in range(e):
        c = int(counts[ex])
        if c == 0:
            continue
        rows = tok[order[starts[ex] : starts[ex] + c]].to(device)
        xe = xs_work.index_select(0, rows).float()
        h13_diag_sum += (xe * xe).sum(dim=0)
        h13_diag[ex] = (xe * xe).mean(dim=0)
        gu_fp = xe @ w13_rot[ex].T
        a_fp = torch.nn.functional.silu(gu_fp[:, :inter]) * gu_fp[:, inter:]
        if h128 is not None:
            a_fp = apply_h128(a_fp, h128)
        act_rms[ex] = a_fp.square().mean(dim=0).sqrt()
        act_amax[ex] = a_fp.abs().amax(dim=0)
    # Cold experts lean on the token-weighted global mean diagonal.
    h13_diag_global = h13_diag_sum / max(total_tokens, 1)
    if shrink_k > 0.0 and total_tokens > 0:
        for ex in range(e):
            alpha = shrink_k / (float(counts[ex]) + shrink_k)
            h13_diag[ex] = (1.0 - alpha) * h13_diag[ex] + alpha * h13_diag_global
    del h13_diag_sum, h13_diag_global
    # SwiGLU SmoothQuant search: per expert, pick the folding scale s of the
    # up / down pair by the exact W8A8 error on sampled routed tokens.
    smooth_s = torch.ones(e, inter, device=device, dtype=torch.float32)
    smooth_alphas = torch.zeros(e, device=device, dtype=torch.float32)
    use_smooth = smooth and hadamard == 0
    if use_smooth:
        for ex in range(e):
            c = int(counts[ex])
            if c == 0:
                continue
            rows = tok[order[starts[ex] : starts[ex] + c]][:sample_per_expert].to(device)
            xe_s = xs_work.index_select(0, rows).float()
            gu_s = xe_s @ w13_rot[ex].T
            a_s = torch.nn.functional.silu(gu_s[:, :inter]) * gu_s[:, inter:]
            y_fp = a_s @ w2_orig[ex].T
            w2_col_amax = w2_orig[ex].abs().amax(dim=0).clamp_min(1e-6)
            best_err = float("inf")
            best_s = torch.ones(inter, device=device)
            best_alpha = 0.0
            for alpha in alphas:
                if alpha == 0.0:
                    s = torch.ones(inter, device=device)
                else:
                    s_raw = (act_amax[ex].clamp_min(1e-6).pow(alpha)
                             / w2_col_amax.pow(1.0 - alpha))
                    s = (s_raw / s_raw.median()).clamp(clamp[0], clamp[1])
                # The exact W8A8 forward of the folded down: dynamic per-token
                # int8 activations against the per-channel int8 folded weight.
                a_scaled = a_s / s
                w2_scaled = w2_orig[ex] * s
                sa = a_scaled.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
                a_q = (a_scaled / sa).round().clamp(-127, 127) * sa
                hd = ((act_rms[ex] / s).square().view(1, 1, inter)
                      if h_scale else None)
                q_c, s_c = _quant_channel_weighted(w2_scaled.unsqueeze(0), hd)
                err = (a_q @ (q_c[0].float() * s_c[0].float()).T
                       - y_fp).square().sum().item()
                if err < best_err:
                    best_err, best_s, best_alpha = err, s, alpha
            smooth_s[ex] = best_s
            smooth_alphas[ex] = best_alpha
    # Fold the winning scales (up rows by 1 / s, down input channels by s),
    # then quantize both halves per channel.
    w13_work = w13_rot.clone()
    w13_work[:, inter:, :] /= smooth_s.unsqueeze(2)  # up rows only
    w2_work = w2_rot * smooth_s.unsqueeze(1)
    q13, s13 = _quant_channel_weighted(
        w13_work, h13_diag.unsqueeze(1) if h_scale else None)
    q2, s2 = _quant_channel_weighted(
        w2_work,
        (act_rms / smooth_s).square().unsqueeze(1) if h_scale else None)
    del w13_work, w2_work
    # Diagnostics on up to 4096 sampled routed rows: the exact W8A8 forward
    # (dynamic per-token int8 on the hidden states and on the SwiGLU
    # activation) against the original weights.
    deq13 = q13.float() * s13.float()
    deq2 = q2.float() * s2.float()
    active = (counts > 0).nonzero(as_tuple=True)[0]
    per = max(1, 4096 // max(int(active.numel()), 1))
    gu_err_sq = torch.zeros((), device=device)
    gu_ref_sq = torch.zeros((), device=device)
    down_err_sq = torch.zeros((), device=device)
    down_ref_sq = torch.zeros((), device=device)
    for ex in active.tolist():
        c = int(counts[ex])
        rows = tok[order[starts[ex] : starts[ex] + c]][:per].to(device)
        xe_ref = xs.index_select(0, rows).float()
        xe_in = xs_work.index_select(0, rows).float()
        sa_x = xe_in.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
        x_q = (xe_in / sa_x).round().clamp(-127, 127) * sa_x
        gu_q = x_q @ deq13[ex].T
        a_q_w8a8 = torch.nn.functional.silu(gu_q[:, :inter]) * gu_q[:, inter:]
        gu_fp = xe_ref @ w13_orig[ex].T
        a_fp = torch.nn.functional.silu(gu_fp[:, :inter]) * gu_fp[:, inter:]
        gu_err_sq += (a_q_w8a8 * smooth_s[ex] - a_fp).square().sum()
        gu_ref_sq += a_fp.square().sum()
        a_in = apply_h128(a_q_w8a8, h128) if h128 is not None else a_q_w8a8
        sa_a = a_in.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
        a_q = (a_in / sa_a).round().clamp(-127, 127) * sa_a
        y_fp = a_fp @ w2_orig[ex].T
        y_q = a_q @ deq2[ex].T
        down_err_sq += (y_q - y_fp).square().sum()
        down_ref_sq += y_fp.square().sum()
    del deq13, deq2
    active_mask = counts > 0
    stats = {
        "gate_up_rel_mse": float((gu_err_sq.sqrt() / gu_ref_sq.clamp_min(1e-24).sqrt()).item()),
        "down_rel_mse": float((down_err_sq.sqrt() / down_ref_sq.clamp_min(1e-24).sqrt()).item()),
        "smooth_alpha_mean": (float(smooth_alphas[active_mask.to(device)].mean().item())
                              if use_smooth and bool(active_mask.any()) else 0.0),
        "zero_experts": int((counts == 0).sum().item()),
        "min_tokens": int(counts.min().item()),
        "median_tokens": int(counts.median().item()),
    }
    del xs, xs_work, w13_orig, w2_orig, w13_rot, w2_rot
    return q13.cpu(), s13.cpu(), q2.cpu(), s2.cpu(), counts, stats