# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B HC combine_and_mix for decode under CUDA graphs (the
engine's output is unchanged): one graph runs the 80 injected HC sites in
layer order with each layer's own int8 weights (4.3 MB a site, so every site
reads its weights from DRAM as in a decode step), median of 5 replays, us per
site:

- `chain`: the current decode chain (hc_combine_norm, the down GEMV through
  dense_w8, hc_silu, the up GEMV and hc_gate_mix);
- `fused`: strix::hc_dec_mix (or the side library `lib`);
- `floor_us`: int8 weights + scales of one site at 230 GB/s.

One `HOTHCK {json}` line per row count.

    --arm k=bench/model/hot_candidates/qwen4_hc_kbench.py:lib=/work/profiles/hot-ab/hip/hc_dec_mix_<tag>.so,rows=1;4;8
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"lib": None, "rows": None}
RECAPTURE_ONLY = True


def _us(torch, fn, n):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fn()
    times = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0 / n)
    del g
    return round(sorted(times)[2], 2)


def patch(lib=None, rows=None):
    import torch
    from qwen4_hc_dec import _chain, _fused, _fused_ok
    from vllm.models.qwen4_exp.amd import hyperconnection as hcm

    from _runner import model_runner

    if lib:
        from _hip import load

        _, packet, _ = load(lib)
    else:
        packet = torch.ops.strix.hc_dec_mix
    layers, sites = {}, []
    for mod in model_runner().model.modules():
        if isinstance(mod, hcm.GatedResidual) and mod.use_combine:
            lin = mod.input_mix_weight_down_block_inject
            layers[lin.weight.data_ptr()] = lin
            sites.append((mod.hc_norm.weight, lin.weight, mod.input_mix_weight_up.weight,
                          mod.config.rms_norm_eps, mod.hc_count, mod.hc_lowrank))
    dev = "cuda"
    for r in [int(x) for x in str(rows or "1;4;8").replace("|", ";").split(";") if x]:
        rec = {"rows": r, "sites": len(sites)}
        try:
            nw0, wd0, wu0, eps0, hc0, low0 = sites[0]
            c = wu0.shape[0] // hc0
            res = torch.randn(r, hc0 * c, device=dev, dtype=torch.bfloat16)
            blk = torch.randn(r, c, device=dev, dtype=torch.bfloat16) * 0.3
            prev = torch.randn(r, wd0.shape[0], device=dev, dtype=torch.bfloat16)
            inj = prev[:, low0:low0 + hc0]
            ok = [_fused_ok(res, wd, wu, hc, low) for _, wd, wu, _, hc, low in sites]
            if any(o is None for o in ok):
                raise RuntimeError("a site has no int8 copy")
            wbytes = sum(o[0][0].shape[0] * o[0][0].shape[1] + o[1][0].shape[0] * o[1][0].shape[1]
                         + 2 * (o[0][1].numel() + o[1][1].numel()) for o in ok) / len(ok)
            rec["floor_us"] = round(wbytes / 230e3, 2)

            def chain():
                for nw, wd, wu, eps, hc, low in sites:
                    _chain(res, blk, inj, nw, wd, wu, eps, hc, low, layers)

            def fused():
                for (nw, wd, wu, eps, hc, low), o in zip(sites, ok):
                    _fused(packet, res, blk, inj, nw, o[0], o[1], eps, hc, low)

            rec["chain"] = _us(torch, chain, len(sites))
            rec["fused"] = _us(torch, fused, len(sites))
        except Exception as e:
            torch.cuda.synchronize()
            rec["error"] = repr(e)[:300]
        print("HOTHCK " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    def undo() -> None:
        pass

    return undo
