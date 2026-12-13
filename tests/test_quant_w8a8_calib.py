# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for the calibrated W8A8 expert path (quant_w8a8.py --calib).
bench/model is not a package, so the modules are imported by path:

- smooth_w8a8_experts.layer: output shapes / dtypes, cold / rare expert
  stability under SwiGLU channel outliers (the SmoothQuant folding must beat
  the unsmoothed exact-W8A8 down error), the backward-compatible smooth /
  h_scale / shrink_k flag combinations, and the hadamard=128 rotation (which
  must beat the unsmoothed baseline on the outliers).
- quant_w8a8._round_up_bf16: the new module's copy must agree with the
  data-free converter's.

All deterministic (fixed torch.manual_seed), CPU only. The outlier layer has
4 up channels 20x the rest (so silu(gate) * up has 4 channels 20x the rest)
and 8 input columns 20x, expert 0 cold (never routed) and expert 3 rare
(routed exactly 8 times)."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "model"))

import quant_w8a8  # noqa: E402
import smooth_w8a8_experts  # noqa: E402

E, H, I, TOP_K = 4, 256, 128, 2  # experts / hidden / inter / top_k
STAT_KEYS = ("gate_up_rel_mse", "down_rel_mse", "smooth_alpha_mean",
             "zero_experts", "min_tokens", "median_tokens")


def _outlier_layer_inputs(seed: int = 7):
    """E=4 / H=256 / I=128 / top_k=2 / T=160 bf16 + int16 inputs for layer():
    strong channel outliers in x (8 columns x20) and in the SwiGLU
    intermediate channels (4 up rows x20, so silu(gate) * up has 4 channels
    20x the rest), expert 0 cold (never routed), expert 3 rare (routed
    exactly 8 times). Deterministic."""
    torch.manual_seed(seed)
    T = 160
    x = torch.randn(T, H) * 0.5
    x[:, [3, 17, 42, 101, 150, 200, 231, 250]] *= 20.0
    w13 = torch.randn(E, 2 * I, H) * 0.05
    w13[:, [I + c for c in (5, 33, 77, 120)], :] *= 20.0  # up rows -> act outliers
    w2 = torch.randn(E, H, I) * 0.05
    ids = torch.randint(1, 3, (T, TOP_K))  # experts 1 and 2 only: expert 0 stays cold
    ids[:4, 0] = 3
    ids[4:8, 1] = 3  # expert 3 rare: exactly 8 routings
    return (w13.to(torch.bfloat16), w2.to(torch.bfloat16),
            x.to(torch.bfloat16), ids.to(torch.int16))


# -- 1. layer shapes / dtypes, cold / rare expert handling ---------------------------------


def test_layer_shapes_dtypes_and_cold_rare_experts():
    w13, w2, x, ids = _outlier_layer_inputs()
    q13, s13, q2, s2, counts, stats = smooth_w8a8_experts.layer(
        w13, w2, x, ids, device="cpu")  # defaults: smooth, h_scale, shrink_k=128
    # Shapes, dtypes, int8 ranges.
    assert q13.shape == (E, 2 * I, H) and q13.dtype == torch.int8
    assert s13.shape == (E, 2 * I, 1) and s13.dtype == torch.bfloat16
    assert q2.shape == (E, H, I) and q2.dtype == torch.int8
    assert s2.shape == (E, H, 1) and s2.dtype == torch.bfloat16
    assert int(q13.min()) >= -127 and int(q13.max()) <= 127
    assert int(q2.min()) >= -127 and int(q2.max()) <= 127
    assert bool((s13 > 0).all()) and bool((s2 > 0).all())
    assert torch.isfinite(s13).all() and torch.isfinite(s2).all()
    # No NaN / Inf anywhere in the dequantized weights.
    assert torch.isfinite(q13.float() * s13.float()).all()
    assert torch.isfinite(q2.float() * s2.float()).all()
    # The per-channel dequantization round trip stays close to the weights
    # (the gate rows are untouched by the smoothing).
    gate_deq = q13[:, :I].float() * s13[:, :I].float()
    rel = ((gate_deq - w13[:, :I].float()).norm(dim=(1, 2))
           / w13[:, :I].float().norm(dim=(1, 2)))
    assert bool((rel < 0.1).all()), rel
    # Cold / rare expert bookkeeping: expert 0 saw nothing, expert 3 exactly 8.
    assert counts.shape == (E,) and counts.dtype == torch.int64
    assert int(counts[0]) == 0 and int(counts[3]) == 8
    assert stats["zero_experts"] == 1
    assert stats["min_tokens"] == 0
    assert int(counts.sum()) == x.size(0) * TOP_K
    # Stats contract.
    assert set(STAT_KEYS) <= set(stats)
    for key in STAT_KEYS:
        v = stats[key]
        assert isinstance(v, (int, float)) and math.isfinite(float(v))


# -- 2. SwiGLU activation outliers: smoothing must win -------------------------------------


def test_smoothing_beats_no_smoothing_on_act_outliers():
    w13, w2, x, ids = _outlier_layer_inputs()
    _, _, _, _, _, stats_on = smooth_w8a8_experts.layer(
        w13, w2, x, ids, device="cpu", smooth=True)
    _, _, _, _, _, stats_off = smooth_w8a8_experts.layer(
        w13, w2, x, ids, device="cpu", smooth=False)
    # The 4 up channels 20x the rest dominate the dynamic per-token int8
    # activation scale; folding them into the down weight must strictly beat
    # the unsmoothed exact-W8A8 forward on the down relative error.
    assert stats_on["down_rel_mse"] < stats_off["down_rel_mse"], \
        (stats_on["down_rel_mse"], stats_off["down_rel_mse"])
    assert stats_on["smooth_alpha_mean"] > 0.0  # the search picked alpha > 0
    # The gate / up side is not made worse by the folding.
    assert stats_on["gate_up_rel_mse"] <= stats_off["gate_up_rel_mse"] * 1.05


# -- 3. Backward-compatible flag combinations ----------------------------------------------


@pytest.mark.parametrize("smooth,h_scale,shrink_k", [
    (False, False, 0.0),   # plain per-channel W8A8, no folding, no shrinkage
    (True, False, 128.0),  # SmoothQuant folding, unweighted clip search
    (False, True, 128.0),  # activation-weighted clip search, no folding
    (True, True, 0.0),     # folding + weighting, cold experts on their own H
])
def test_backward_compatible_flags(smooth, h_scale, shrink_k):
    w13, w2, x, ids = _outlier_layer_inputs()
    q13, s13, q2, s2, counts, stats = smooth_w8a8_experts.layer(
        w13, w2, x, ids, device="cpu",
        smooth=smooth, h_scale=h_scale, shrink_k=shrink_k)
    assert q13.shape == (E, 2 * I, H) and q13.dtype == torch.int8
    assert s13.shape == (E, 2 * I, 1) and s13.dtype == torch.bfloat16
    assert q2.shape == (E, H, I) and q2.dtype == torch.int8
    assert s2.shape == (E, H, 1) and s2.dtype == torch.bfloat16
    assert torch.isfinite(s13).all() and torch.isfinite(s2).all()
    assert bool((s13 > 0).all()) and bool((s2 > 0).all())
    assert int(counts[0]) == 0 and int(counts[3]) == 8
    for key in STAT_KEYS:
        assert math.isfinite(float(stats[key]))
    if not smooth:
        assert stats["smooth_alpha_mean"] == 0.0


# -- 4. _quant_channel_weighted basics ------------------------------------------------------


def test_quant_channel_weighted_matches_datafree_and_handles_zero_rows():
    torch.manual_seed(3)
    w = torch.randn(2, 16, 32) * 0.1
    w[0, 3] = 0.0  # an all-zero row: q = 0, s = 1
    q, s = smooth_w8a8_experts._quant_channel_weighted(w)
    assert q.shape == (2, 16, 32) and q.dtype == torch.int8
    assert s.shape == (2, 16, 1) and s.dtype == torch.bfloat16
    assert bool((s > 0).all()) and torch.isfinite(s).all()
    assert bool((q[0, 3] == 0).all()) and float(s[0, 3]) == 1.0
    # 2-D input is promoted and squeezed back.
    q2, s2 = smooth_w8a8_experts._quant_channel_weighted(w[1])
    assert q2.shape == (16, 32) and s2.shape == (16, 1)
    # q / s are self-consistent: q = round(w / s) clamped, and s is one of
    # the candidate clip-search scales (the ratio grid is this module's own,
    # not quant_w8a8's).
    assert torch.equal(
        q2, (w[1] / s2.float()).round_().clamp(-127, 127).to(torch.int8))
    amax = w[1].abs().amax(dim=1, keepdim=True)
    cand = torch.stack([smooth_w8a8_experts._round_up_bf16(amax * (r / 127.0))
                        for r in smooth_w8a8_experts.CLIP_RATIOS])  # [11, 16, 1]
    assert (s2.float().unsqueeze(0) == cand.float()).any(dim=0).all()
    # h_diag weights the search (and never breaks it, including all-zero).
    hd = torch.rand(2, 1, 32)
    qw, sw = smooth_w8a8_experts._quant_channel_weighted(w, hd)
    assert qw.shape == q.shape and sw.shape == s.shape
    assert bool((sw > 0).all()) and torch.isfinite(sw).all()
    qz, sz = smooth_w8a8_experts._quant_channel_weighted(w, torch.zeros(2, 1, 32))
    assert torch.equal(qz, q) and torch.equal(sz, s)  # zero energy -> unweighted
    # The new module's bf16 round-up agrees with quant_w8a8's.
    probe = torch.rand(64) * 0.05 + 1e-4
    assert torch.equal(smooth_w8a8_experts._round_up_bf16(probe),
                       quant_w8a8._round_up_bf16(probe))


# -- 5. hadamard=128: round trip and outlier suppression ------------------------------------


def test_hadamard128_roundtrip_and_outlier_suppression():
    w13, w2, x, ids = _outlier_layer_inputs()
    q13, s13, q2, s2, counts, stats = smooth_w8a8_experts.layer(
        w13, w2, x, ids, device="cpu", hadamard=128)
    # Shapes, dtypes, int8 ranges.
    assert q13.shape == (E, 2 * I, H) and q13.dtype == torch.int8
    assert s13.shape == (E, 2 * I, 1) and s13.dtype == torch.bfloat16
    assert q2.shape == (E, H, I) and q2.dtype == torch.int8
    assert s2.shape == (E, H, 1) and s2.dtype == torch.bfloat16
    assert int(q13.min()) >= -127 and int(q13.max()) <= 127
    assert int(q2.min()) >= -127 and int(q2.max()) <= 127
    assert bool((s13 > 0).all()) and bool((s2 > 0).all())
    assert torch.isfinite(s13).all() and torch.isfinite(s2).all()
    # The dequantization round trip (q * s) stays finite everywhere.
    assert torch.isfinite(q13.float() * s13.float()).all()
    assert torch.isfinite(q2.float() * s2.float()).all()
    # Cold / rare expert bookkeeping is unaffected by the rotation.
    assert int(counts[0]) == 0 and int(counts[3]) == 8
    assert stats["zero_experts"] == 1
    assert int(counts.sum()) == x.size(0) * TOP_K
    # Stats contract; the rotation replaces the SwiGLU folding, so no alpha
    # was searched.
    assert set(STAT_KEYS) <= set(stats)
    for key in STAT_KEYS:
        assert math.isfinite(float(stats[key]))
    assert stats["smooth_alpha_mean"] == 0.0
    # The 128-pt rotation spreads the channel outliers over all columns, so
    # the down relative error must be finite and strictly beat the unsmoothed
    # exact-W8A8 baseline.
    _, _, _, _, _, base = smooth_w8a8_experts.layer(
        w13, w2, x, ids, device="cpu", smooth=False, hadamard=0)
    assert math.isfinite(stats["down_rel_mse"])
    assert stats["down_rel_mse"] < base["down_rel_mse"], \
        (stats["down_rel_mse"], base["down_rel_mse"])