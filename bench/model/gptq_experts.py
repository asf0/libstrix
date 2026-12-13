# SPDX-License-Identifier: GPL-3.0-only
"""GPTQ of one MoE layer's routed experts, all experts batched (quant_w4a16.py
--calib).

Symmetric int4 with static groups along K (no activation reordering: the
strix int4 kernels read group g of a row from columns [g * group, (g + 1) *
group)). Per expert e, H = mean of x x^T over the calibration tokens routed to
e, shrunk toward the token-weighted global mean (shrink_k: a cold expert leans
on the global Hessian): the hidden states for gate / up (one H for both), and
act = silu(x Wg^T) * (x Wu^T) of the already quantized gate / up for down
(whose per-expert damping grows for experts that saw few tokens). Columns are
quantized left to right; each column's error, scaled by the inverse Hessian's
Cholesky factor, is spread over the columns to its right (Frantar et al.,
GPTQ). A group's scale is chosen when the sweep reaches the group, from the
columns as updated so far, by the squared-error clip search of
quant_w4a16.quant_group, weighted by the undamped Hessian diagonal when
h_scale. The up / down pair is first refolded by the per-channel AWQ scales of
_search_swiglu_smooth (down scaled by s, up by 1 / s), picked by the folded
down's act^2-weighted error. Experts that saw no tokens get the global Hessian
when shrink_k > 0, else H = I, i.e. plain round-to-nearest.
"""

import math

import torch

CLIP_RATIOS = tuple(1.0 - 0.02 * i for i in range(16))  # 1.0 .. 0.70

# Exact BF16-rounded 16-level Lloyd-Max quantizer for N(0, 1) (normalized so
# max(|lut|) == 1.0), matching kLut16Bf16 / kLut16F32 in csrc/moe/w4_lut16.h.
LUT16_VALUES = (
    -1.0,         -0.7578125,     -0.58984375,  -0.453125,
    -0.3359375,   -0.2314453125,  -0.1328125,   -0.04345703125,
     0.04345703125, 0.1328125,     0.2314453125, 0.3359375,
     0.453125,     0.58984375,     0.7578125,    1.0,
)


def make_hadamard(n: int = 128, device: str | torch.device = "cpu",
                  dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthogonal normalized Sylvester Hadamard matrix H of size [n, n]."""
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    h = h / math.sqrt(n)
    return h.to(device=device, dtype=dtype)


def apply_h128(t: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    """Apply 128-pt Hadamard rotation along the last dimension of t."""
    shape = t.shape
    d = shape[-1]
    if d % 128 != 0:
        raise ValueError(f"last dim {d} not a multiple of 128")
    return (t.reshape(*shape[:-1], d // 128, 128) @ h128).reshape(shape)


def _lut16_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lut = torch.tensor(LUT16_VALUES, device=device, dtype=torch.float32)
    mids = 0.5 * (lut[:-1] + lut[1:])
    return lut, mids


def _bf16_scale(s: torch.Tensor) -> torch.Tensor:
    return torch.where(s > 0, s, torch.ones_like(s)).to(torch.bfloat16).float()


def _group_scale(w: torch.Tensor, h_diag: torch.Tensor | None = None,
                 lut: torch.Tensor | None = None,
                 mids: torch.Tensor | None = None) -> torch.Tensor:
    """w [E, N, G] fp32 -> bf16-exact fp32 scale [E, N, 1] (clip search).
    h_diag [E, 1, G] (non-negative) weights the squared error per group;
    zero-energy groups fall back to the unweighted MSE."""
    amax = w.abs().amax(dim=2, keepdim=True)
    weight = None
    if h_diag is not None:
        weight = h_diag.clamp_min(0.0)
        dead = weight.sum(dim=2, keepdim=True) == 0
        weight = torch.where(dead, torch.ones_like(weight), weight)
    best_err = best_s = None
    for r in CLIP_RATIOS:
        if lut is None:
            s = _bf16_scale(amax * (r / 7.0))
            err = (w / s).round().clamp(-8, 7).mul(s).sub(w).square()
        else:
            s = _bf16_scale(amax * r)
            idx = torch.bucketize(w / s, mids)
            err = (lut[idx] * s - w).square()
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


def gptq(w: torch.Tensor, h: torch.Tensor, group: int, damp: float = 0.01,
         block: int = 128, h_scale: bool = True,
         per_expert_damp: torch.Tensor | None = None,
         lut16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """w [E, N, K] fp32 (modified in place), h [E, K, K] fp32 (its diagonal
    modified in place).

    per_expert_damp [E, 1] (None: the scalar damp) damps each expert's
    diagonal on its own. h_scale weights each group's clip search by the
    undamped Hessian diagonal. lut16 uses the 16-level Gaussian LUT instead of
    uniform int4 (stored as idx - 8 in -8..7 so pack() keeps nibble 0..15).
    An ill-conditioned expert that fails Cholesky grows its added damping x10
    per retry (3 retries) instead of crashing.

    Returns (q int8 [E, N, K] in -8..7, scale fp32 [E, N, K / group])."""
    e, n, k = w.shape
    dev = w.device
    lut, mids = _lut16_tables(dev) if lut16 else (None, None)
    # The undamped diagonal, for the group scale search; zero for experts that
    # saw no tokens (their groups fall back to the unweighted MSE).
    h_diag_orig = torch.diagonal(h, dim1=1, dim2=2).clamp_min(0.0).clone()
    # Inputs an expert never saw (or no tokens at all) get a unit diagonal.
    hd = torch.diagonal(h, dim1=1, dim2=2)
    hd[hd == 0] = 1.0
    mean = hd.mean(dim=1, keepdim=True)
    damp_t = (per_expert_damp.to(dtype=hd.dtype, device=hd.device)
              if per_expert_damp is not None else damp)
    hd += damp_t * mean
    # Hinv = H^-1, then its upper Cholesky factor; the added damping grows
    # x10 per retry on an ill-conditioned expert.
    added = damp_t
    for attempt in range(4):
        try:
            lch = torch.linalg.cholesky(h)
            hinv = torch.cholesky_inverse(lch)
            u = torch.linalg.cholesky(hinv, upper=True)
            break
        except (torch.linalg.LinAlgError, RuntimeError):
            if attempt == 3:
                raise
            hd += (9.0 * added) * mean
            added = added * 10.0
    del lch, hinv
    q = torch.empty(e, n, k, dtype=torch.int8, device=dev)
    scales = torch.empty(e, n, k // group, device=dev)
    if block % group:
        raise ValueError(f"block {block} not a multiple of group {group}")
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        wb = w[:, :, i1:i2].clone()
        err = torch.zeros_like(wb)
        ub = u[:, i1:i2, i1:i2]
        s = None
        for j in range(i2 - i1):
            col = i1 + j
            if col % group == 0:
                hd_g = (h_diag_orig[:, col : col + group].unsqueeze(1)
                        if h_scale else None)
                s = _group_scale(wb[:, :, j : j + group], hd_g, lut, mids)
                scales[:, :, col // group] = s[:, :, 0]
            wj = wb[:, :, j]
            if lut is None:
                qj = (wj / s[:, :, 0]).round().clamp(-8, 7)
                q[:, :, col] = qj.to(torch.int8)
                q_val = qj
            else:
                idx = torch.bucketize(wj / s[:, :, 0], mids)
                q[:, :, col] = (idx - 8).to(torch.int8)
                q_val = lut[idx]
            d = ub[:, j, j].unsqueeze(1)  # [E, 1]
            ej = (wj - q_val * s[:, :, 0]) / d
            # spread over the block's remaining columns
            wb[:, :, j + 1 :] -= ej.unsqueeze(2) * ub[:, j, j + 1 :].unsqueeze(1)
            err[:, :, j] = ej
        w[:, :, i1:i2] = wb
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(err, u[:, i1:i2, i2:])
    return q, scales


def _search_swiglu_smooth(w2_f: torch.Tensor, act_rms: torch.Tensor,
                          counts: torch.Tensor, group: int, h_scale: bool = True,
                          alphas: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8),
                          clamp: tuple[float, float] = (0.25, 4.0)
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel AWQ folding scales of the up / down pair, by search.

    w2_f fp32 [E, H, I], act_rms fp32 [E, I], counts [E]. For each alpha the
    down would be scaled by s = (act / median act) ** alpha (clamped), int4
    quantized per group (weighted by the folded activation energy
    (act / s) ** 2 when h_scale) and divided back by s; the act ** 2-weighted
    error against w2_f picks the best alpha per expert (experts without
    tokens keep s = 1). Returns (best_s [E, I], best_alpha [E])."""
    e, h, i = w2_f.shape
    ng = i // group
    dead = counts.to(w2_f.device) == 0  # [E] experts that saw no tokens
    act_clamped = act_rms.clamp_min(1e-6)
    med = act_clamped.median(dim=1, keepdim=True).values  # [E, 1]
    act_rms_sq = act_rms.square().unsqueeze(1)  # [E, 1, I]
    base = act_clamped / med  # [E, I]
    best_err = torch.full((e,), float("inf"), device=w2_f.device)
    best_s = torch.ones_like(act_rms)
    best_alpha = torch.zeros(e, device=w2_f.device)
    for alpha in alphas:
        s = base.pow(alpha).clamp(clamp[0], clamp[1])  # [E, I]
        s[dead] = 1.0  # experts without tokens: no folding
        # One [E * (I / group), H, group] row per (expert, group): every row
        # of a group shares the group's diagonal, so the whole search runs in
        # one vectorized clip search. A real copy: with I == group the
        # permuted tensor keeps size-1 group dimensions, which reshape would
        # happily keep as a view -- the in-place round trip below must not
        # write into w2_f.
        w2_g = torch.empty(e * ng, h, group, dtype=w2_f.dtype, device=w2_f.device)
        w2_g.view(e, ng, h, group).copy_(w2_f.view(e, h, ng, group).permute(0, 2, 1, 3))
        w2_g.mul_(s.view(e, ng, group).unsqueeze(1).reshape(e * ng, 1, group))
        # Clip-search weight: the folded activation energy (act / s) ** 2, so
        # the scaled-weight error maps onto the act-weighted output error.
        hd = ((act_rms / s).square().view(e, 1, ng, group).transpose(1, 2)
              .reshape(e * ng, 1, group) if h_scale else None)
        sg = _group_scale(w2_g, hd)  # [E * ng, H, 1]
        w2_g.div_(sg).round_().clamp_(-8, 7).mul_(sg)  # the int4 round trip
        q = w2_g.view(e, ng, h, group).permute(0, 2, 1, 3).reshape(e, h, i)
        # Undo the folding, then the act ** 2-weighted error of the layer.
        err = q.div_(s.unsqueeze(1)).sub_(w2_f).square_().mul_(act_rms_sq).sum(dim=(1, 2))
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better.unsqueeze(1), s, best_s)
        best_alpha = torch.where(better, torch.full_like(best_alpha, alpha), best_alpha)
    best_s = torch.where(dead.unsqueeze(1), torch.ones_like(best_s), best_s)
    best_alpha = torch.where(dead, torch.zeros_like(best_alpha), best_alpha)
    return best_s, best_alpha


def dequantize(q: torch.Tensor, scales: torch.Tensor, group: int,
               lut16: bool = False) -> torch.Tensor:
    """Dequantize gptq() output [E, N, K] int8 (-8..7) and [E, N, K/group] scales."""
    e, n, k = q.shape
    if lut16:
        lut, _ = _lut16_tables(q.device)
        vals = lut[(q.to(torch.int64) + 8)]
    else:
        vals = q.float()
    return (vals.view(e, n, k // group, group) * scales.float().unsqueeze(3)).view(e, n, k)


def layer(w13: torch.Tensor, w2: torch.Tensor, x: torch.Tensor, ids: torch.Tensor,
          group: int, device: str = "cuda", log=print, damp: float = 0.01,
          shrink_k: float = 128.0, smooth: bool = True, h_scale: bool = True,
          hadamard: int = 0, lut16: bool = False):
    """One MoE layer. w13 bf16 [E, 2I, H] (gate rows first), w2 bf16 [E, H, I],
    x bf16 [T, H] (CPU), ids int [T, top_k] (CPU).

    hadamard=128 applies a 128-pt orthogonal Hadamard rotation to inputs and
    weights (disabling SwiGLU diagonal folding); lut16=True uses the 16-level
    symmetric Gaussian LUT instead of uniform symmetric int4.

    Returns q13 int8 [E, 2I, H], s13 fp32 [E, 2I, H / group], q2, s2 (CPU),
    per-expert token counts and a stats dict (gate_up / down relative errors
    against the original weights, the mean smoothing alpha, token counts)."""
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
    h128 = make_hadamard(128, device=device, dtype=torch.float32) if hadamard == 128 else None
    xs_work = apply_h128(xs.float(), h128).to(torch.bfloat16) if h128 is not None else xs
    w13_rot_orig = apply_h128(w13_orig, h128) if h128 is not None else w13_orig
    w2_rot_orig = apply_h128(w2_orig, h128) if h128 is not None else w2_orig
    h13 = torch.zeros(e, hdim, hdim, device=device)
    h13_sum = torch.zeros(hdim, hdim, device=device)
    act_rms = torch.zeros(e, inter, device=device)
    for ex in range(e):
        c = int(counts[ex])
        if c == 0:
            continue
        rows = tok[order[starts[ex] : starts[ex] + c]].to(device)
        xe = xs_work.index_select(0, rows).float()
        h13[ex] = xe.T @ xe
        h13_sum += h13[ex]
        h13[ex] /= c
        gu_fp = xe @ w13_rot_orig[ex].T
        a_fp = torch.nn.functional.silu(gu_fp[:, :inter]) * gu_fp[:, inter:]
        act_rms[ex] = a_fp.square().mean(dim=0).sqrt()
    # Cold experts lean on the token-weighted global mean Hessian.
    total_tokens = int(counts.sum().item())
    h13_global = h13_sum / max(total_tokens, 1)
    del h13_sum
    if shrink_k > 0.0 and total_tokens > 0:
        for ex in range(e):
            alpha = shrink_k / (float(counts[ex]) + shrink_k)
            h13[ex] = (1.0 - alpha) * h13[ex] + alpha * h13_global
    del h13_global
    use_smooth = smooth and hadamard == 0 and not lut16
    if use_smooth:
        smooth_s, smooth_alphas = _search_swiglu_smooth(w2_orig, act_rms, counts, group,
                                                        h_scale=h_scale)
        w13_work = w13_rot_orig.clone()
        w13_work[:, inter:, :] /= smooth_s.unsqueeze(2)  # up rows only
        w2_work = w2_rot_orig * smooth_s.unsqueeze(1)
    else:
        smooth_s = torch.ones(e, inter, device=device, dtype=torch.float32)
        smooth_alphas = torch.zeros(e, device=device, dtype=torch.float32)
        w13_work = w13_rot_orig.clone()
        w2_work = w2_rot_orig.clone()
    q13, s13 = gptq(w13_work, h13, group, damp=damp, h_scale=h_scale, lut16=lut16)
    del h13, w13_work
    deq13 = dequantize(q13, s13, group, lut16=lut16)
    h2 = torch.zeros(e, inter, inter, device=device)
    for ex in range(e):
        c = int(counts[ex])
        if c == 0:
            continue
        rows = tok[order[starts[ex] : starts[ex] + c]].to(device)
        xe = xs_work.index_select(0, rows).float()
        gu = xe @ deq13[ex].T
        a = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        if h128 is not None:
            a = apply_h128(a, h128)
        h2[ex] = (a.T @ a) / c
    # No cross-expert shrinkage of h2 (the intermediate channels do not align
    # across experts): few-token experts just get a stronger damping instead.
    damp2 = None
    if shrink_k > 0.0:
        counts_f = counts.to(device=device, dtype=torch.float32)
        damp2 = damp + 0.1 * (shrink_k / (counts_f + shrink_k))
        damp2 = torch.where(counts_f > 0, damp2, torch.full_like(damp2, damp)).unsqueeze(1)
    q2, s2 = gptq(w2_work, h2, group, damp=damp, h_scale=h_scale, per_expert_damp=damp2,
                  lut16=lut16)
    del h2, w2_work
    deq2 = dequantize(q2, s2, group, lut16=lut16)
    # Diagnostics on up to 4096 sampled routed rows: the folded/rotated,
    # quantized gate_up and down against the original weights.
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
        gu_fp = xe_ref @ w13_orig[ex].T
        gu_q = xe_in @ deq13[ex].T
        a_fp = torch.nn.functional.silu(gu_fp[:, :inter]) * gu_fp[:, inter:]
        a_q = torch.nn.functional.silu(gu_q[:, :inter]) * gu_q[:, inter:]
        a_q_unscaled = a_q * smooth_s[ex]
        gu_err_sq += (a_q_unscaled - a_fp).square().sum()
        gu_ref_sq += a_fp.square().sum()
        a_q_w2 = apply_h128(a_q, h128) if h128 is not None else a_q
        y_fp = a_fp @ w2_orig[ex].T
        y_q = a_q_w2 @ deq2[ex].T
        down_err_sq += (y_q - y_fp).square().sum()
        down_ref_sq += y_fp.square().sum()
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
    del deq13, deq2, xs, xs_work, w13_orig, w2_orig, w13_rot_orig, w2_rot_orig
    return q13.cpu(), s13.cpu(), q2.cpu(), s2.cpu(), counts, stats
