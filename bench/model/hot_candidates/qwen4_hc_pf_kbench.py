# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B HC combine_and_mix at prefill row counts under CUDA graphs
(the engine's output is unchanged; the arm is rejected after printing): one
GatedResidual's weights, random activations, ms per call (median of 5 replays
of `reps` calls), for

- the current chain and its parts: `cn` (strix_hc_combine_norm), `down`
  (the down linear's quant method), `silu` (hc_silu), `up` (the plugin's up
  GEMM + gate mix);
- `libs`: side libraries of hc_prefill_mix_bf16 (`;`-separated, named by
  their file);
- floors: `mem_ms` (bytes the op must move at 230 GB/s).

One `HOTHCPFK {json}` line per row count.

    --arm k=bench/model/hot_candidates/qwen4_hc_pf_kbench.py:rows=2048;8192,libs=/work/.../a.so;/work/.../b.so
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"rows": None, "libs": None, "reps": None}
RECAPTURE_ONLY = True


def _ms(torch, fn, reps):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(reps):
            fn()
    t = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b) / reps)
    del g
    return round(sorted(t)[2], 4)


def patch(rows=None, libs=None, reps=None):
    import torch
    import strix_vllm.qwen4_exp as qe
    from vllm.models.qwen4_exp.amd import hyperconnection as hcm
    from vllm.models.qwen4_exp.amd.ops import hc as hc_ops

    from _runner import model_runner
    from qwen4_hc_pf import fp32_ref, run

    reps = int(reps or 10)
    mod = next(m for m in model_runner().model.modules()
               if isinstance(m, hcm.GatedResidual) and m.use_combine)
    w_down = mod.input_mix_weight_down_block_inject.weight
    w_up = mod.input_mix_weight_up.weight
    norm_w = mod.hc_norm.weight
    eps, hc, low = mod.config.rms_norm_eps, mod.hc_count, mod.hc_lowrank
    ops = []
    for p in (libs or "").split(";"):
        if p:
            from _hip import load

            _, op, _ = load(p)
            ops.append((Path(p).stem, op))
    for r in [int(x) for x in str(rows or "2048;8192").split(";")]:
        d = w_down.shape[1]
        gen = torch.Generator(device="cuda").manual_seed(0)
        res = torch.randn(r, d, device="cuda", generator=gen).to(torch.bfloat16)
        bo = torch.randn(r, d // hc, device="cuda", generator=gen).to(torch.bfloat16)
        inj_full = torch.randn(r, w_down.shape[0], device="cuda", generator=gen).to(torch.bfloat16)
        inj = inj_full[:, low:low + hc]
        rec = {"rows": r}
        args = (res, bo, inj, norm_w, w_down, w_up, eps, hc, low)
        rec["chain"] = _ms(torch, lambda: qe._hc_cam_chain(*args), reps)
        out, xn = torch.ops.vllm.strix_hc_combine_norm(res, bo, inj, norm_w, eps, hc)
        lin = mod.input_mix_weight_down_block_inject
        down = lin.quant_method.apply(lin, xn)
        lowrank = hc_ops._hc_silu(down[:, :low], hc)
        rec["cn"] = _ms(torch, lambda: torch.ops.vllm.strix_hc_combine_norm(
            res, bo, inj, norm_w, eps, hc), reps)
        rec["down"] = _ms(torch, lambda: lin.quant_method.apply(lin, xn), reps)
        rec["silu"] = _ms(torch, lambda: hc_ops._hc_silu(down[:, :low], hc), reps)
        rec["up"] = _ms(torch, lambda: qe._hc_up_gate_mix(xn, lowrank, w_up, hc, qe._hc_unfused),
                        reps)
        ref = fp32_ref(*args) if r <= 8192 else None
        for name, op in ops:
            rec[name] = _ms(torch, lambda: run(op, *args), reps)
            if ref is not None:
                got = run(op, *args)
                rec[name + "_err"] = [
                    round(float((got[i].float() - ref[i]).abs().max() / ref[i].abs().max()), 5)
                    for i in range(3)]
        if ref is not None:
            got = qe._hc_cam_chain(*args)
            rec["chain_err"] = [
                round(float((got[i].float() - ref[i]).abs().max() / ref[i].abs().max()), 5)
                for i in range(3)]
        # res + bo read, out written (cn+down); out read, y written (up)
        mem = r * d * 2 * 2 + r * (d // hc) * 2 + r * d * 2 + r * (d // hc) * 2
        rec["mem_ms"] = round(mem / 230e9 * 1e3, 4)
        print("HOTHCPFK " + json.dumps(rec), flush=True)

    def undo():
        pass

    return undo
