# SPDX-License-Identifier: GPL-3.0-only
"""strix::hc_prefill_mix_bf16: Qwen4-35B-A3B's hyper-connection
combine_and_mix for prefill rows (combine + per-stream norm + down GEMM split
by stream, reduce + silu, up GEMM fused with the gate mix), against

  - the unfused chain in torch with vLLM's bf16 rounding points (combine,
    normed state, down projection, silu, gate): out exact up to an FMA step,
    the rest within a bf16 step or two;
  - an fp32 reference (no intermediate rounding).

The injection comes in as a column slice of a [rows, 272] buffer, as the
previous site's down projection hands it over; the down weight has 256
low-rank rows, 4 injection rows and 12 padding rows like the checkpoint's.
Row counts cover partial 64-row tiles and both kernel-1 variants (prefetch
from 8192 rows).

    bench/container/run.sh python -m pytest tests/test_hc_prefill_mix.py -q
    STRIX_HC_PF_LIB=/work/profiles/hot-ab/hip/hc_prefill_mix_bf16_<tag>.so \\
        bench/container/run.sh python -m pytest tests/test_hc_prefill_mix.py -q
"""

import json
import os
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

_LIB = os.environ.get("STRIX_HC_PF_LIB", "")
HC = 4
LOW = 256
ND = 272


def _op():
    if not _LIB:
        return torch.ops.strix.hc_prefill_mix_bf16
    p = Path(_LIB).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _chain(res, blk, inj, nw, wd, wu, eps):
    """The unfused ops' rounding points (hc_combine_norm, the down linear,
    hc_silu, the up linear, hc_gate_mix)."""
    n, d = res.shape
    c = d // HC
    g = 2.0 * torch.sigmoid(inj.float() / HC)
    out = _bf(res.float() + (blk.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d))
    o = out.view(n, HC, c)
    rr = torch.rsqrt(o.pow(2).sum(-1, keepdim=True) / c + eps)
    y0 = o * rr
    xn = _bf((y0 + y0 * nw.float().view(HC, c)).view(n, d))
    down = _bf(xn @ wd.float().t())
    v = down[:, :LOW] / HC
    lowr = _bf(v * torch.sigmoid(v))
    gate = _bf(lowr @ wu.float().t())
    y = _bf((torch.sigmoid(gate) * xn).view(n, HC, c).sum(1) / HC)
    return out, down, y


def _fp32(res, blk, inj, nw, wd, wu, eps):
    n, d = res.shape
    c = d // HC
    g = 2.0 * torch.sigmoid(inj.float() / HC)
    out = res.float() + (blk.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d)
    o = out.view(n, HC, c)
    xn = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).view(n, d) * (1 + nw.float())
    down = xn @ wd.float().t()
    v = down[:, :LOW] / HC
    gate = (v * torch.sigmoid(v)) @ wu.float().t()
    y = (torch.sigmoid(gate) * xn).view(n, HC, c).mean(1)
    return out, down, y


def _case(rows, c, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    d = HC * c
    res = torch.randn(rows, d, device=dev, dtype=torch.bfloat16) * 4
    blk = torch.randn(rows, c, device=dev, dtype=torch.bfloat16)
    prev = torch.randn(rows, ND, device=dev, dtype=torch.bfloat16)
    inj = prev[:, LOW:LOW + HC]
    nw = (torch.randn(d, device=dev) * 0.2).to(torch.bfloat16)
    wd = (torch.randn(ND, d, device=dev) * d**-0.5).to(torch.bfloat16)
    wu = (torch.randn(d, LOW, device=dev) * LOW**-0.5).to(torch.bfloat16)
    return res, blk, inj, nw, wd, wu


def _run(res, blk, inj, nw, wd, wu, eps):
    n, d = res.shape
    nan = float("nan")
    out = torch.full_like(res, nan)
    y = torch.full((n, d // HC), nan, device="cuda", dtype=torch.bfloat16)
    down = torch.full((n, ND), nan, device="cuda", dtype=torch.bfloat16)
    lowrank = torch.full((n, LOW), nan, device="cuda", dtype=torch.bfloat16)
    part = torch.full((HC, n, LOW + HC), nan, device="cuda", dtype=torch.float32)
    rr = torch.full((n, HC), nan, device="cuda", dtype=torch.float32)
    _op()(out, y, down, lowrank, part, rr, res, blk, inj, nw, wd, wu, eps)
    return out, down, y


@pytest.mark.parametrize("rows,c", [(512, 2048), (777, 2048), (8192 + 40, 2048), (600, 512)])
def test_matches_chain_and_fp32(rows, c):
    res, blk, inj, nw, wd, wu = _case(rows, c)
    eps = 1e-6
    out, down, y = _run(res, blk, inj, nw, wd, wu, eps)
    c_out, c_down, c_y = _chain(res, blk, inj, nw, wd, wu, eps)
    # One rounding each; FMA contraction can move a value across a bf16
    # rounding boundary (one step). The GEMM operand is bf16(out * (1 + nw))
    # with 1/rms applied in fp32 afterwards, so the injection columns and y
    # differ from the chain by up to a few bf16 steps.
    torch.testing.assert_close(out.float(), c_out, rtol=8e-3, atol=1e-6)
    inj_cols = slice(LOW, LOW + HC)
    torch.testing.assert_close(down[:, inj_cols].float(), c_down[:, inj_cols],
                               rtol=3e-2, atol=1e-2)
    torch.testing.assert_close(y.float(), c_y, rtol=3e-2, atol=4e-3)
    f_out, f_down, f_y = _fp32(res, blk, inj, nw, wd, wu, eps)
    for got, ref, chain in ((out, f_out, c_out), (down[:, inj_cols], f_down[:, inj_cols],
                                                  c_down[:, inj_cols]), (y, f_y, c_y)):
        scale = ref.abs().max()
        err = (got.float() - ref).abs().max() / scale
        chain_err = (chain - ref).abs().max() / scale
        assert err < 2e-2, err
        assert err <= 1.5 * chain_err + 1e-3, (err, chain_err)
    # Only the injection columns of down are written.
    assert torch.isnan(down[:, :LOW]).all() and torch.isnan(down[:, LOW + HC:]).all()
    assert torch.isfinite(y).all()


def test_rejects_bad_shapes():
    res, blk, inj, nw, wd, wu = _case(512, 2048)
    n, d = res.shape
    args = dict(out=torch.empty_like(res), y=res.new_empty(n, d // HC), down=res.new_empty(n, ND),
                lowrank=res.new_empty(n, LOW),
                part=torch.empty(HC, n, LOW + HC, device="cuda"),
                rr=torch.empty(n, HC, device="cuda"))
    with pytest.raises(RuntimeError):  # low rank 128
        _op()(*args.values(), res, blk, inj, nw, wd, wu[:, :128].contiguous(), 1e-6)
    with pytest.raises(RuntimeError):  # C not a multiple of 256
        r2 = res[:, : HC * 384].contiguous()
        _op()(args["out"][:, : HC * 384], args["y"][:, :384], args["down"], args["lowrank"],
              args["part"], args["rr"], r2, blk[:, :384].contiguous(), inj,
              nw[: HC * 384].contiguous(), wd[:, : HC * 384].contiguous(),
              wu[: HC * 384].contiguous(), 1e-6)
