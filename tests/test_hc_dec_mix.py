# SPDX-License-Identifier: GPL-3.0-only
"""strix::hc_dec_mix: Qwen4-35B-A3B's and Qwen3.8-Flash-Next's
hyper-connection combine_and_mix for decode (1-8 rows; stage A combines in every block to 6 rows, after a
separate combine-norm kernel at 7-8) on int8 copies of the HC weights, against

  - the unfused chain in torch with the same bf16 rounding points (combine,
    normed state, down projection, silu, gate) and the skinny GEMV's fp16
    activations: out exact, the rest within a bf16 step or two;
  - an fp32 reference (dequantized weights, no intermediate rounding).

The injection comes in as a column slice of a [rows, ND] buffer, as the
previous layer's down projection hands it over; weight rows are padded as
dense_w8 pads them. Flash-Next's low rank 320 has dense_w8's per-channel Wu
(one scale per row); a final mixer (use_combine=False) has ND = L down rows.

    bench/container/run.sh python -m pytest tests/test_hc_dec_mix.py -q
    STRIX_HC_DEC_LIB=/work/profiles/hot-ab/hip/hc_dec_mix_<tag>.so \\
        bench/container/run.sh python -m pytest tests/test_hc_dec_mix.py -q
"""

import json
import os
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

_LIB = os.environ.get("STRIX_HC_DEC_LIB", "")
HC = 4


def _op():
    if not _LIB:
        return torch.ops.strix.hc_dec_mix
    p = Path(_LIB).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


def _quantize(w: torch.Tensor, pad: int):
    """dense_w8's layout: uint8b128 [N, K] (rows padded by `pad` bytes), bf16
    scales per 128 columns, or one per row ([N]) when K % 128 != 0."""
    n, k = w.shape
    g = 128 if k % 128 == 0 else k
    wf = w.float().view(n, k // g, g)
    s = (wf.abs().amax(-1) / 127.0).clamp_min(1e-12)
    q = (torch.round(wf / s[..., None]).clamp(-127, 127) + 128).to(torch.uint8).view(n, k)
    buf = torch.empty((n, k + pad), dtype=torch.uint8, device=w.device)
    buf[:, :k] = q
    if g == k:
        s = s.view(n)
    return buf[:, :k], s.to(torch.bfloat16).contiguous()


def _deq(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    if s.dim() == 1:
        return (q.float() - 128.0) * s.float()[:, None]
    return ((q.float() - 128.0).view(n, k // 128, 128) * s.float()[..., None]).view(n, k)


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _chain(res, blk, inj, nw, wd, wu, eps, low):
    """The unfused ops' rounding points."""
    n, d = res.shape
    c = d // HC
    g = 2.0 * torch.sigmoid(inj.float() / HC)
    out = _bf(res.float() + (blk.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d))
    o = out.view(n, HC, c)
    rr = torch.rsqrt(o.pow(2).sum(-1, keepdim=True) / c + eps)
    y0 = o * rr
    xn = _bf((y0 + y0 * nw.float().view(HC, c)).view(n, d))
    down = _bf(xn.half().float() @ _deq(*wd).t())
    v = down[:, :low] / HC
    lowr = _bf(v * torch.sigmoid(v))
    gate = _bf(lowr.half().float() @ _deq(*wu).t())
    y = _bf((torch.sigmoid(gate) * xn).view(n, HC, c).sum(1) / HC)
    return out, xn, down, y


def _fp32(res, blk, inj, nw, wd, wu, eps, low):
    n, d = res.shape
    c = d // HC
    g = 2.0 * torch.sigmoid(inj.float() / HC)
    out = res.float() + (blk.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d)
    o = out.view(n, HC, c)
    xn = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).view(n, d) * (1 + nw.float())
    down = xn @ _deq(*wd).t()
    v = down[:, :low] / HC
    gate = (v * torch.sigmoid(v)) @ _deq(*wu).t()
    y = (torch.sigmoid(gate) * xn).view(n, HC, c).mean(1)
    return out, xn, down, y


def _case(rows, c, low, nd, pad, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    d = HC * c
    res = torch.randn(rows, d, device=dev, dtype=torch.bfloat16) * 4
    blk = torch.randn(rows, c, device=dev, dtype=torch.bfloat16)
    prev = torch.randn(rows, max(nd, low + 16), device=dev, dtype=torch.bfloat16)
    inj = prev[:, low:low + HC]
    nw = (torch.randn(d, device=dev) * 0.2).to(torch.bfloat16)
    wd = _quantize(torch.randn(nd, d, device=dev) * d**-0.5, pad)
    wu = _quantize(torch.randn(d, low, device=dev) * low**-0.5, pad)
    return res, blk, inj, nw, wd, wu


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize(
    "c,low,nd,pad",
    [
        (2048, 256, 272, 128),  # Qwen4-35B-A3B
        (512, 128, 144, 0),
        (1024, 512, 528, 16),
        (2048, 256, 256, 128),  # Qwen4-35B-A3B final mixer
        (2560, 320, 336, 0),  # Flash-Next (per-channel Wu)
        (2560, 320, 320, 0),  # Flash-Next final mixer
    ],
)
def test_matches_chain_and_fp32(rows, c, low, nd, pad):
    res, blk, inj, nw, wd, wu = _case(rows, c, low, nd, pad)
    eps = 1e-6
    d = HC * c
    nan = float("nan")
    out = torch.full((rows, d), nan, device="cuda", dtype=torch.bfloat16)
    xn = torch.full_like(out, nan)
    down = torch.full((rows, nd), nan, device="cuda", dtype=torch.bfloat16)
    y = torch.full((rows, c), nan, device="cuda", dtype=torch.bfloat16)
    part = torch.full((HC, rows, nd), nan, device="cuda", dtype=torch.float32)
    _op()(out, xn, down, y, part, res, blk, inj, nw, wd[0], wd[1], wu[0], wu[1], eps)
    c_out, c_xn, c_down, c_y = _chain(res, blk, inj, nw, wd, wu, eps, low)
    # One rounding each; FMA contraction can move a value across a bf16
    # rounding boundary (one step).
    torch.testing.assert_close(out.float(), c_out, rtol=8e-3, atol=1e-6)
    torch.testing.assert_close(xn.float(), c_xn, rtol=8e-3, atol=1e-3)
    torch.testing.assert_close(down.float(), c_down, rtol=1.6e-2, atol=2e-3)
    torch.testing.assert_close(y.float(), c_y, rtol=1.6e-2, atol=2e-3)
    f_out, f_xn, f_down, f_y = _fp32(res, blk, inj, nw, wd, wu, eps, low)
    for got, ref in ((out, f_out), (down, f_down), (y, f_y)):
        err = (got.float() - ref).abs().max() / ref.abs().max()
        assert err < 2e-2, err
    assert torch.isfinite(y).all() and torch.isfinite(down).all()


def test_rejects_bad_shapes():
    res, blk, inj, nw, wd, wu = _case(9, 512, 128, 144, 0)
    out = torch.empty_like(res)
    with pytest.raises(RuntimeError):
        _op()(out, torch.empty_like(res), res.new_empty(9, 144), res.new_empty(9, 512),
              torch.empty(HC * 9 * 144, device="cuda"), res, blk, inj, nw, wd[0], wd[1],
              wu[0], wu[1], 1e-6)
    # Per-row Wu scales of the wrong count.
    res, blk, inj, nw, wd, wu = _case(2, 2560, 320, 336, 0)
    out = torch.empty_like(res)
    with pytest.raises(RuntimeError):
        _op()(out, torch.empty_like(res), res.new_empty(2, 336), res.new_empty(2, 2560),
              torch.empty(HC * 2 * 336, device="cuda"), res, blk, inj, nw, wd[0], wd[1],
              wu[0], wu[1][:-1], 1e-6)
