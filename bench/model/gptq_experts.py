# SPDX-License-Identifier: GPL-3.0-only
"""GPTQ of one MoE layer's routed experts, all experts batched (quant_w4a16.py
--calib).

Symmetric int4 with static groups along K (no activation reordering: the
strix int4 kernels read group g of a row from columns [g * group, (g + 1) *
group)). Per expert e, H = sum of x x^T over the calibration tokens routed to
e: the hidden states for gate / up (one H for both), and act = silu(x Wg^T) *
(x Wu^T) of the already quantized gate / up for down. Columns are quantized
left to right; each column's error, scaled by the inverse Hessian's Cholesky
factor, is spread over the columns to its right (Frantar et al., GPTQ). A
group's scale is chosen when the sweep reaches the group, from the columns as
updated so far, by the squared-error clip search of quant_w4a16.quant_group.
Experts that saw no tokens get H = I, i.e. plain round-to-nearest.
"""

import torch

CLIP_RATIOS = tuple(1.0 - 0.025 * i for i in range(13))


def _bf16_scale(s: torch.Tensor) -> torch.Tensor:
    return torch.where(s > 0, s, torch.ones_like(s)).to(torch.bfloat16).float()


def _group_scale(w: torch.Tensor) -> torch.Tensor:
    """w [E, N, G] fp32 -> bf16-exact fp32 scale [E, N, 1] (clip search)."""
    amax = w.abs().amax(dim=2, keepdim=True)
    best_err = best_s = None
    for r in CLIP_RATIOS:
        s = _bf16_scale(amax * (r / 7.0))
        err = (w / s).round().clamp(-8, 7).mul(s).sub(w).square().sum(2, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    return best_s


def gptq(w: torch.Tensor, h: torch.Tensor, group: int, damp: float = 0.01,
         block: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """w [E, N, K] fp32 (modified in place), h [E, K, K] fp32 (its diagonal
    modified in place).

    Returns (q int8 [E, N, K] in -8..7, scale fp32 [E, N, K / group])."""
    e, n, k = w.shape
    dev = w.device
    # Inputs an expert never saw (or no tokens at all) get a unit diagonal.
    hd = torch.diagonal(h, dim1=1, dim2=2)
    hd[hd == 0] = 1.0
    mean = hd.mean(dim=1, keepdim=True)
    hd += damp * mean
    # Hinv = H^-1, then its upper Cholesky factor.
    lch = torch.linalg.cholesky(h)
    hinv = torch.cholesky_inverse(lch)
    u = torch.linalg.cholesky(hinv, upper=True)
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
                s = _group_scale(wb[:, :, j : j + group])
                scales[:, :, col // group] = s[:, :, 0]
            wj = wb[:, :, j]
            qj = (wj / s[:, :, 0]).round().clamp(-8, 7)
            q[:, :, col] = qj.to(torch.int8)
            d = ub[:, j, j].unsqueeze(1)  # [E, 1]
            ej = (wj - qj * s[:, :, 0]) / d
            # spread over the block's remaining columns
            wb[:, :, j + 1 :] -= ej.unsqueeze(2) * ub[:, j, j + 1 :].unsqueeze(1)
            err[:, :, j] = ej
        w[:, :, i1:i2] = wb
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(err, u[:, i1:i2, i2:])
    return q, scales


def layer(w13: torch.Tensor, w2: torch.Tensor, x: torch.Tensor, ids: torch.Tensor,
          group: int, device: str = "cuda", log=print):
    """One MoE layer. w13 bf16 [E, 2I, H] (gate rows first), w2 bf16 [E, H, I],
    x bf16 [T, H] (CPU), ids int [T, top_k] (CPU).

    Returns q13 int8 [E, 2I, H], s13 fp32 [E, 2I, H / group], q2, s2 (CPU) and
    per-expert token counts."""
    e, n2i, hdim = w13.shape
    inter = n2i // 2
    flat = ids.reshape(-1).long()
    tok = torch.arange(ids.size(0)).repeat_interleave(ids.size(1))
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=e)
    starts = torch.cumsum(counts, 0) - counts
    xs = x.to(device)
    h13 = torch.zeros(e, hdim, hdim, device=device)
    for ex in range(e):
        c = int(counts[ex])
        if c == 0:
            continue
        rows = tok[order[starts[ex] : starts[ex] + c]].to(device)
        xe = xs.index_select(0, rows).float()
        h13[ex] = xe.T @ xe
    q13, s13 = gptq(w13.to(device).float(), h13, group)
    del h13
    deq13 = (q13.float().view(e, n2i, hdim // group, group) * s13.unsqueeze(3)).view(e, n2i, hdim)
    h2 = torch.zeros(e, inter, inter, device=device)
    for ex in range(e):
        c = int(counts[ex])
        if c == 0:
            continue
        rows = tok[order[starts[ex] : starts[ex] + c]].to(device)
        xe = xs.index_select(0, rows).float()
        gu = xe @ deq13[ex].T
        a = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        h2[ex] = a.T @ a
    del deq13, xs
    q2, s2 = gptq(w2.to(device).float(), h2, group)
    del h2
    return q13.cpu(), s13.cpu(), q2.cpu(), s2.cpu(), counts
