# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for the Phase 1 quantization upgrades of the W4A16 calibration
path. bench/model is not a package, so the modules are imported by path:

- gptq_experts.layer: the AWQ SwiGLU up (1/s) / down (s) folding identity,
  output shapes / dtypes, cold / rare expert stability under channel outliers,
  the backward-compatible smooth / h_scale / shrink_k flag combinations, and
  the hadamard=128 / lut16=True options (pack / unpack round trip and the
  outlier suppression of the rotation + Gaussian LUT);
- quant_w4a16: the int4 pack / unpack round trip and the RTN baseline used for
  the quality comparison;
- capture_moe_inputs.windows: round-robin sampling over the wikitext /
  --extra source pools (including the transformers-5 dict return of
  apply_chat_template).

All deterministic (fixed torch.manual_seed / random.Random), CPU only.
The tests run with I == group (128 == 128), which also covers the folded
down scratch copy of _search_swiglu_smooth (reshape keeps a view of w2_f
there when the group dimension has size 1); the hadamard=128 / lut16 test
uses group = 32 (both H = 256 and I = 128 are multiples of 32).
"""

import json
import math
import random
import string
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "model"))

import capture_moe_inputs  # noqa: E402
import gptq_experts  # noqa: E402
import quant_w4a16  # noqa: E402

E, H, I, TOP_K, GROUP = 4, 256, 128, 2, 128  # experts / hidden / inter / top_k / int4 group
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


def _down_rel_mse(w13, w2, x, ids, deq13, deq2):
    """The layer's down diagnostic (relative RMS output error of the routed
    experts, gate_up and down quantization included) against given
    dequantized weights, over every routed row of every active expert."""
    e, n2i, _ = w13.shape
    inter = n2i // 2
    flat = ids.reshape(-1).long()
    tok = torch.arange(ids.size(0)).repeat_interleave(ids.size(1))
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=e)
    starts = torch.cumsum(counts, 0) - counts
    err_sq = ref_sq = 0.0
    for ex in range(e):
        c = int(counts[ex])
        if c == 0:
            continue
        rows = tok[order[starts[ex]:starts[ex] + c]]
        xe = x.index_select(0, rows).float()
        gu_fp = xe @ w13[ex].float().T
        a_fp = torch.nn.functional.silu(gu_fp[:, :inter]) * gu_fp[:, inter:]
        gu_q = xe @ deq13[ex].T
        a_q = torch.nn.functional.silu(gu_q[:, :inter]) * gu_q[:, inter:]
        y_fp = a_fp @ w2[ex].float().T
        y_q = a_q @ deq2[ex].T
        err_sq += (y_q - y_fp).square().sum().item()
        ref_sq += y_fp.square().sum().item()
    return math.sqrt(err_sq / max(ref_sq, 1e-24))


def _rtn(w):
    """Data-free RTN of one [N, K] bf16 expert matrix: quant_group + unpack."""
    packed, scale = quant_w4a16.quant_group(w, GROUP)
    return quant_w4a16.unpack(packed, scale, GROUP)


# -- 1. SwiGLU up (1/s) / down (s) folding ------------------------------------------------


def test_swiglu_up_down_fold_invariance():
    """Folding up by 1/s and down by s leaves the fp32 SwiGLU output unchanged
    (the identity gptq_experts.layer relies on for AWQ smoothing)."""
    torch.manual_seed(0)
    T, inter = 64, I
    x = torch.randn(T, H)
    w13 = torch.randn(2 * inter, H) * 0.05  # gate = :I, up = I:
    w2 = torch.randn(H, inter) * 0.05
    s = torch.rand(inter) * 1.5 + 0.5  # positive [0.5, 2.0]
    gate, up = w13[:inter], w13[inter:]
    w13_fold = w13.clone()
    w13_fold[inter:] = up / s[:, None]
    w2_fold = w2 * s[None, :]
    ref = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ w2.T
    fold = ((torch.nn.functional.silu(x @ gate.T) * (x @ w13_fold[inter:].T))
            @ w2_fold.T)
    torch.testing.assert_close(fold, ref, rtol=1e-5, atol=1e-5)


# -- 2. layer shapes / dtypes and the pack / unpack round trip ----------------------------


def test_layer_shapes_dtypes_and_pack_roundtrip():
    torch.manual_seed(1)
    T = 96
    w13 = (torch.randn(E, 2 * I, H) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(E, H, I) * 0.05).to(torch.bfloat16)
    x = (torch.randn(T, H) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, TOP_K)).to(torch.int16)
    q13, s13, q2, s2, counts, stats = gptq_experts.layer(
        w13, w2, x, ids, GROUP, device="cpu")
    # Shapes, dtypes, int4 ranges.
    assert q13.shape == (E, 2 * I, H) and q13.dtype == torch.int8
    assert int(q13.min()) >= -8 and int(q13.max()) <= 7
    assert s13.shape == (E, 2 * I, H // GROUP) and s13.dtype == torch.float32
    assert q2.shape == (E, H, I) and q2.dtype == torch.int8
    assert int(q2.min()) >= -8 and int(q2.max()) <= 7
    assert s2.shape == (E, H, I // GROUP) and s2.dtype == torch.float32
    assert bool((s13 > 0).all()) and bool((s2 > 0).all())
    assert torch.isfinite(s13).all() and torch.isfinite(s2).all()
    assert counts.shape == (E,) and counts.dtype == torch.int64
    assert int(counts.sum()) == T * TOP_K
    # Stats contract.
    assert set(STAT_KEYS) <= set(stats)
    for key in STAT_KEYS:
        v = stats[key]
        assert isinstance(v, (int, float)) and math.isfinite(float(v))
    assert stats["gate_up_rel_mse"] > 0.0 and stats["down_rel_mse"] > 0.0
    # pack / unpack round trip, exact against q * bf16 scale.
    for e in range(E):
        p13 = quant_w4a16.pack(q13[e])
        assert p13.dtype == torch.int32 and p13.shape == (2 * I, H // 8)
        sc13 = s13[e].to(torch.bfloat16)
        deq13 = quant_w4a16.unpack(p13, sc13, GROUP)
        assert torch.equal(deq13, q13[e].float() * sc13.float().repeat_interleave(GROUP, dim=1))
        p2 = quant_w4a16.pack(q2[e])
        assert p2.dtype == torch.int32 and p2.shape == (H, I // 8)
        sc2 = s2[e].to(torch.bfloat16)
        deq2 = quant_w4a16.unpack(p2, sc2, GROUP)
        assert torch.equal(deq2, q2[e].float() * sc2.float().repeat_interleave(GROUP, dim=1))


# -- 3. Synthetic outlier quality, cold / rare expert stability ---------------------------


def test_outlier_layer_quality_and_cold_rare_experts():
    w13, w2, x, ids = _outlier_layer_inputs()
    q13, s13, q2, s2, counts, stats = gptq_experts.layer(
        w13, w2, x, ids, GROUP, device="cpu")  # defaults: smooth, h_scale, shrink_k=128
    # All finite (no NaN / Inf; the Cholesky retries never blew up).
    for t in (s13, s2):
        assert torch.isfinite(t).all() and bool((t > 0).all())
    for key in STAT_KEYS:
        assert math.isfinite(float(stats[key]))
    # Cold / rare expert bookkeeping: expert 0 saw nothing, expert 3 exactly 8.
    assert int(counts[0]) == 0 and int(counts[3]) == 8
    assert stats["zero_experts"] == 1
    assert stats["min_tokens"] == 0
    assert int(counts.sum()) == x.size(0) * TOP_K
    # The upgraded layer must beat both RTN and legacy GPTQ on the down error.
    deq13 = torch.stack([_rtn(w13[e]) for e in range(E)])
    deq2 = torch.stack([_rtn(w2[e]) for e in range(E)])
    rtn_mse = _down_rel_mse(w13, w2, x, ids, deq13, deq2)
    _, _, _, _, _, legacy = gptq_experts.layer(
        w13, w2, x, ids, GROUP, device="cpu",
        smooth=False, h_scale=False, shrink_k=0.0)
    assert stats["down_rel_mse"] < rtn_mse, (stats["down_rel_mse"], rtn_mse)
    assert stats["down_rel_mse"] < legacy["down_rel_mse"], \
        (stats["down_rel_mse"], legacy["down_rel_mse"])


# -- 4. Backward-compatible flag combinations ---------------------------------------------


@pytest.mark.parametrize("smooth,h_scale,shrink_k", [
    (False, False, 0.0),   # legacy GPTQ path (RTN for cold experts)
    (True, False, 128.0),  # AWQ folding, unweighted clip search
    (False, True, 128.0),  # Hessian-weighted clip search, no folding
])
def test_backward_compatible_flags(smooth, h_scale, shrink_k):
    w13, w2, x, ids = _outlier_layer_inputs()
    q13, s13, q2, s2, counts, stats = gptq_experts.layer(
        w13, w2, x, ids, GROUP, device="cpu",
        smooth=smooth, h_scale=h_scale, shrink_k=shrink_k)
    assert q13.shape == (E, 2 * I, H) and q13.dtype == torch.int8
    assert q2.shape == (E, H, I) and q2.dtype == torch.int8
    assert torch.isfinite(s13).all() and torch.isfinite(s2).all()
    assert bool((s13 > 0).all()) and bool((s2 > 0).all())
    for key in STAT_KEYS:
        assert math.isfinite(float(stats[key]))


# -- 5. hadamard=128 / lut16=True: round trip and outlier suppression ----------------------


def test_gptq_hadamard128_and_lut16_roundtrip_and_quality():
    w13, w2, x, ids = _outlier_layer_inputs()
    group = 32  # H = 256 and I = 128 are both multiples of 32
    q13, s13, q2, s2, counts, stats = gptq_experts.layer(
        w13, w2, x, ids, group=group, device="cpu", hadamard=128, lut16=True)
    # Shapes, dtypes, int4 ranges (the LUT indices are stored as idx - 8 in
    # -8..7 so pack() keeps nibbles 0..15).
    assert q13.shape == (E, 2 * I, H) and q13.dtype == torch.int8
    assert int(q13.min()) >= -8 and int(q13.max()) <= 7
    assert s13.shape == (E, 2 * I, H // group) and s13.dtype == torch.float32
    assert q2.shape == (E, H, I) and q2.dtype == torch.int8
    assert int(q2.min()) >= -8 and int(q2.max()) <= 7
    assert s2.shape == (E, H, I // group) and s2.dtype == torch.float32
    assert bool((s13 > 0).all()) and bool((s2 > 0).all())
    assert torch.isfinite(s13).all() and torch.isfinite(s2).all()
    # Stats contract; the rotation replaces the SwiGLU folding, so no alpha
    # was searched.
    assert set(STAT_KEYS) <= set(stats)
    for key in STAT_KEYS:
        assert math.isfinite(float(stats[key]))
    assert stats["smooth_alpha_mean"] == 0.0
    # pack / unpack round trip against dequantize(): unpack(pack(q), bf16
    # scale) equals dequantize(q, bf16-cast scale) exactly, and stays within
    # the bf16 scale cast of dequantize(q, fp32 scale).
    deq13 = gptq_experts.dequantize(q13, s13, group, lut16=True)
    deq2 = gptq_experts.dequantize(q2, s2, group, lut16=True)
    deq13_bf = gptq_experts.dequantize(q13, s13.to(torch.bfloat16), group, lut16=True)
    deq2_bf = gptq_experts.dequantize(q2, s2.to(torch.bfloat16), group, lut16=True)
    for e in range(E):
        p13 = quant_w4a16.pack(q13[e])
        assert p13.dtype == torch.int32 and p13.shape == (2 * I, H // 8)
        rt13 = quant_w4a16.unpack(p13, s13[e].to(torch.bfloat16), group, lut16=True)
        assert torch.equal(rt13, deq13_bf[e])
        torch.testing.assert_close(rt13, deq13[e], rtol=1e-2, atol=1e-3)
        p2 = quant_w4a16.pack(q2[e])
        assert p2.dtype == torch.int32 and p2.shape == (H, I // 8)
        rt2 = quant_w4a16.unpack(p2, s2[e].to(torch.bfloat16), group, lut16=True)
        assert torch.equal(rt2, deq2_bf[e])
        torch.testing.assert_close(rt2, deq2[e], rtol=1e-2, atol=1e-3)
    # The 128-pt rotation spreads the channel outliers over all columns and
    # the Gaussian LUT rounds them better than uniform int4: the down error
    # must be strictly below the unrotated uniform-int4 baseline.
    _, _, _, _, _, base = gptq_experts.layer(
        w13, w2, x, ids, group=group, device="cpu")  # hadamard=0, lut16=False
    assert stats["down_rel_mse"] < base["down_rel_mse"], \
        (stats["down_rel_mse"], base["down_rel_mse"])


# -- 6. capture_moe_inputs.windows round-robin multi-source sampling ----------------------


def _source_of(window):
    """Classify a window by its token id range: the mock tokenizer maps A-Z
    (wikitext), a-z (jsonl extra) and 0-9 (plain-text extra) to disjoint
    ord() ranges."""
    lo, hi = min(window), max(window)
    if 65 <= lo and hi <= 90:
        return "wiki"
    if 97 <= lo and hi <= 122:
        return "jsonl"
    if 48 <= lo and hi <= 57:
        return "plain"
    raise AssertionError(f"mixed / unknown source window: {window[:4]}")


def test_capture_windows_round_robin(tmp_path):
    class MockTok:
        def encode(self, text):
            return [ord(c) for c in text if c.isalnum()]

        def apply_chat_template(self, messages, tokenize=True):
            text = " ".join(m["content"] for m in messages)
            # transformers 5 returns a dict (return_dict defaults to True there)
            return {"input_ids": [ord(c) for c in text if c.isalnum()]}

    rng = random.Random(0)
    words = lambda n, chars: " ".join(  # noqa: E731
        "".join(rng.choice(chars) for _ in range(7)) for _ in range(n))
    wiki = tmp_path / "wiki.txt"
    wiki.write_text(words(30, string.ascii_uppercase) + "\n")
    extra_jsonl = tmp_path / "extra.jsonl"
    extra_jsonl.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": words(6, string.ascii_lowercase)},
            {"role": "assistant", "content": words(6, string.ascii_lowercase)}]}) + "\n"
        + json.dumps({"text": words(8, string.ascii_lowercase)}) + "\n")
    extra_plain = tmp_path / "extra.txt"
    extra_plain.write_text(words(20, string.digits) + "\n")

    args = SimpleNamespace(wikitext=str(wiki), chat=None,
                           extra=[str(extra_jsonl), str(extra_plain)],
                           chunks=6, chunk_tokens=16, seed=0)
    seqs = capture_moe_inputs.windows(MockTok(), args)
    assert len(seqs) == 6
    assert all(len(w) == 16 for w in seqs)
    # Round robin over the three non-empty pools: 2 windows from each.
    assert Counter(_source_of(w) for w in seqs) == {"wiki": 2, "jsonl": 2, "plain": 2}