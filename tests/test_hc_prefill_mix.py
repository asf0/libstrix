# SPDX-License-Identifier: GPL-3.0-only
"""strix::hc_prefill_mix_bf16: Qwen4-35B-A3B's and Qwen3.8-Flash-Next's
hyper-connection combine_and_mix for prefill rows (combine + per-stream norm + down GEMM split
by stream, reduce + silu, up GEMM fused with the gate mix), against

  - the unfused chain in torch with vLLM's bf16 rounding points (combine,
    normed state, down projection, silu, gate): out exact up to an FMA step,
    the rest within a bf16 step or two;
  - an fp32 reference (no intermediate rounding).

The injection comes in as a column slice of a [rows, ND] buffer, as the
previous site's down projection hands it over; the down weight has L
low-rank rows, 4 injection rows and padding to 16 rows like the checkpoint's
(Qwen4-35B-A3B: L 256, ND 272, C 2048; Flash-Next: L 320, ND 336, C 2560),
or the L rows alone (a final mixer, use_combine=False: no injection columns,
down not written). Row counts cover partial 64-row tiles and both kernel-1
variants (prefetch from 8192 rows).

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
# (C, L, ND): Qwen4-35B-A3B's sites and final mixer, Flash-Next's.
SHAPES = [(2048, 256, 272), (2048, 256, 256), (2560, 320, 336), (2560, 320, 320)]


def _op():
    if not _LIB:
        return torch.ops.strix.hc_prefill_mix_bf16
    p = Path(_LIB).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _chain(res, blk, inj, nw, wd, wu, eps, low=LOW):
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
    v = down[:, :low] / HC
    lowr = _bf(v * torch.sigmoid(v))
    gate = _bf(lowr @ wu.float().t())
    y = _bf((torch.sigmoid(gate) * xn).view(n, HC, c).sum(1) / HC)
    return out, down, y


def _fp32(res, blk, inj, nw, wd, wu, eps, low=LOW):
    n, d = res.shape
    c = d // HC
    g = 2.0 * torch.sigmoid(inj.float() / HC)
    out = res.float() + (blk.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d)
    o = out.view(n, HC, c)
    xn = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).view(n, d) * (1 + nw.float())
    down = xn @ wd.float().t()
    v = down[:, :low] / HC
    gate = (v * torch.sigmoid(v)) @ wu.float().t()
    y = (torch.sigmoid(gate) * xn).view(n, HC, c).mean(1)
    return out, down, y


def _case(rows, c, seed=0, low=LOW, nd=ND):
    torch.manual_seed(seed)
    dev = "cuda"
    d = HC * c
    res = torch.randn(rows, d, device=dev, dtype=torch.bfloat16) * 4
    blk = torch.randn(rows, c, device=dev, dtype=torch.bfloat16)
    # The previous site's down (a final mixer's input injection comes from a
    # layer site with injection rows).
    prev = torch.randn(rows, max(nd, low + 16), device=dev, dtype=torch.bfloat16)
    inj = prev[:, low:low + HC]
    nw = (torch.randn(d, device=dev) * 0.2).to(torch.bfloat16)
    wd = (torch.randn(nd, d, device=dev) * d**-0.5).to(torch.bfloat16)
    wu = (torch.randn(d, low, device=dev) * low**-0.5).to(torch.bfloat16)
    return res, blk, inj, nw, wd, wu


def _run(res, blk, inj, nw, wd, wu, eps):
    n, d = res.shape
    nd, low = wd.shape[0], wu.shape[1]
    nan = float("nan")
    out = torch.full_like(res, nan)
    y = torch.full((n, d // HC), nan, device="cuda", dtype=torch.bfloat16)
    down = torch.full((n, nd), nan, device="cuda", dtype=torch.bfloat16)
    lowrank = torch.full((n, low), nan, device="cuda", dtype=torch.bfloat16)
    p = low + (HC if nd != low else 0)
    part = torch.full((HC, n, p), nan, device="cuda", dtype=torch.float32)
    rr = torch.full((n, HC), nan, device="cuda", dtype=torch.float32)
    _op()(out, y, down, lowrank, part, rr, res, blk, inj, nw, wd, wu, eps)
    return out, down, y


@pytest.mark.parametrize("rows,c", [(512, 2048), (777, 2048), (8192 + 40, 2048), (600, 512)])
def test_matches_chain_and_fp32(rows, c):
    _check(rows, c, LOW, ND)


@pytest.mark.parametrize("rows", [512, 777, 8192 + 40])
@pytest.mark.parametrize("c,low,nd", SHAPES[1:])
def test_flash_next_and_final_mixer(rows, c, low, nd):
    _check(rows, c, low, nd)


def _check(rows, c, low, nd):
    res, blk, inj, nw, wd, wu = _case(rows, c, low=low, nd=nd)
    eps = 1e-6
    out, down, y = _run(res, blk, inj, nw, wd, wu, eps)
    c_out, c_down, c_y = _chain(res, blk, inj, nw, wd, wu, eps, low)
    # One rounding each; FMA contraction can move a value across a bf16
    # rounding boundary (one step). The GEMM operand is bf16(out * (1 + nw))
    # with 1/rms applied in fp32 afterwards, so the injection columns and y
    # differ from the chain by up to a few bf16 steps.
    torch.testing.assert_close(out.float(), c_out, rtol=8e-3, atol=1e-6)
    torch.testing.assert_close(y.float(), c_y, rtol=3e-2, atol=4e-3)
    f_out, f_down, f_y = _fp32(res, blk, inj, nw, wd, wu, eps, low)
    checked = [(out, f_out, c_out), (y, f_y, c_y)]
    if nd == low:
        # A final mixer's down: nothing written.
        assert torch.isnan(down).all()
    else:
        inj_cols = slice(low, low + HC)
        torch.testing.assert_close(down[:, inj_cols].float(), c_down[:, inj_cols],
                                   rtol=3e-2, atol=1e-2)
        checked.append((down[:, inj_cols], f_down[:, inj_cols], c_down[:, inj_cols]))
        # Only the injection columns of down are written.
        assert torch.isnan(down[:, :low]).all() and torch.isnan(down[:, low + HC:]).all()
    for got, ref, chain in checked:
        scale = ref.abs().max()
        err = (got.float() - ref).abs().max() / scale
        chain_err = (chain - ref).abs().max() / scale
        assert err < 2e-2, err
        assert err <= 1.5 * chain_err + 1e-3, (err, chain_err)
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
    with pytest.raises(RuntimeError):  # down rows between L and L + 4
        _op()(*args.values(), res, blk, inj, nw, wd[: LOW + 2].contiguous(), wu, 1e-6)
    with pytest.raises(RuntimeError):  # a final mixer's part is [4, M, L]
        _op()(args["out"], args["y"], args["down"], args["lowrank"], args["part"], args["rr"],
              res, blk, inj, nw, wd[:LOW].contiguous(), wu, 1e-6)
    with pytest.raises(RuntimeError):  # C not a multiple of 256
        r2 = res[:, : HC * 384].contiguous()
        _op()(args["out"][:, : HC * 384], args["y"][:, :384], args["down"], args["lowrank"],
              args["part"], args["rr"], r2, blk[:, :384].contiguous(), inj,
              nw[: HC * 384].contiguous(), wd[:, : HC * 384].contiguous(),
              wu[: HC * 384].contiguous(), 1e-6)
