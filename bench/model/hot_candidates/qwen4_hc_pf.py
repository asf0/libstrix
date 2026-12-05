# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B HC combine_and_mix for prefill rows on strix::hc_prefill_mix_bf16
(combine + per-stream norm + down GEMM split by stream, reduce + silu, the up
GEMM fused with the gate mix on the combined streams) instead of
hc_combine_norm, the hipBLASLt down GEMM, hc_silu and hc_up_gate_mix on the
written normed state. The plugin's strix_hc_combine_and_mix op calls
`strix_vllm.qwen4_exp._hc_cam_chain` for every row count it does not run on
hc_dec_mix, so the swap is a module attribute (eager prefill only).

- `lib`: a side library of hc_prefill_mix_bf16 (bench/model/hot_hip_build.py);
  none: torch.ops.strix.hc_prefill_mix_bf16 of the image.
- `min_rows`: rows from which the new op runs (default 512).
- `check=N`: the first N layers' live calls (rows <= 8192) also run the
  current chain and an fp32 reference of the same inputs: errors relative to
  the reference's max |value| for out, y (the block input) and the injection,
  one `HOTHCPF {json}` line per check at undo.

    --arm pf=bench/model/hot_candidates/qwen4_hc_pf.py:lib=/work/profiles/hot-ab/hip/hc_prefill_mix_bf16_<tag>.so
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"lib": None, "min_rows": None, "check": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def fp32_ref(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    import torch

    r = residual.float()
    n, d = r.shape
    c = d // hc
    g = 2.0 * torch.sigmoid(injection.float() / hc)
    out = r + (block_output.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d)
    o = out.view(n, hc, c)
    xn = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).view(n, d)
    xn = xn * (1.0 + norm_w.float())
    down = xn @ w_down.float().t()
    lr = down[:, :low] / hc
    lr = lr * torch.sigmoid(lr)
    gate = lr @ w_up.float().t()
    y = (torch.sigmoid(gate) * xn).view(n, hc, c).mean(1)
    return out, y, down[:, low:low + hc]


def shapes_ok(residual, block_output, injection, norm_w, w_down, w_up, hc, low):
    import torch

    n, d = residual.shape
    return (
        hc == 4
        and residual.dtype == block_output.dtype == w_down.dtype == w_up.dtype == torch.bfloat16
        and d % (4 * 32) == 0
        and w_down.shape == (272, d)
        and w_up.shape == (d, low)
        and low == 256
        and norm_w.numel() == d
        and norm_w.is_contiguous()
        and residual.stride(1) == 1
        and residual.stride(0) % 8 == 0
        and residual.data_ptr() % 16 == 0
        and injection.stride(1) == 1
        and w_down.stride(1) == 1
        and w_down.stride(0) % 8 == 0
        and w_up.stride(1) == 1
        and w_up.stride(0) % 8 == 0
    )


def run(op, residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    import torch

    n, d = residual.shape
    nd = w_down.shape[0]
    if not (block_output.stride(1) == 1 and block_output.stride(0) % 8 == 0
            and block_output.data_ptr() % 16 == 0):
        block_output = block_output.contiguous()
    out = torch.empty_like(residual)
    y = residual.new_empty((n, d // hc))
    down = residual.new_empty((n, nd))
    lowrank = residual.new_empty((n, low))
    part = torch.empty((hc, n, low + hc), dtype=torch.float32, device=residual.device)
    rr = torch.empty((n, hc), dtype=torch.float32, device=residual.device)
    op(out, y, down, lowrank, part, rr, residual, block_output, injection, norm_w, w_down,
       w_up, float(eps))
    return out, y, down[:, low:low + hc]


def patch(lib=None, min_rows=None, check=None):
    import torch
    from hot_swap_ext import counted
    import strix_vllm.qwen4_exp as qe

    if lib:
        from _hip import load

        _, op, _ = load(lib)
    else:
        op = torch.ops.strix.hc_prefill_mix_bf16
    lo = int(min_rows or 512)
    st = {"left": int(check or 0), "seen": set(), "records": [], "calls": 0}
    orig = qe._hc_cam_chain

    def chain(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
        args = (residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low)
        if not (residual.shape[0] >= lo
                and shapes_ok(residual, block_output, injection, norm_w, w_down, w_up, hc, low)):
            return orig(*args)
        st["calls"] += 1
        res = run(op, *args)
        if (st["left"] > 0 and residual.shape[0] <= 8192
                and w_down.data_ptr() not in st["seen"]):
            st["seen"].add(w_down.data_ptr())
            st["left"] -= 1
            c = orig(*args)
            ref = fp32_ref(*args)
            rec = {"rows": int(residual.shape[0]), "layer": len(st["seen"]) - 1}
            for nm, i in (("out", 0), ("y", 1), ("inj", 2)):
                scale = float(ref[i].abs().max()) or 1.0
                rec[nm] = {
                    "new_rel": round(float((res[i].float() - ref[i]).abs().max()) / scale, 6),
                    "chain_rel": round(float((c[i].float() - ref[i]).abs().max()) / scale, 6),
                    "new_vs_chain_rel": round(
                        float((res[i].float() - c[i].float()).abs().max()) / scale, 6),
                    "new_rms": round(float((res[i].float() - ref[i]).pow(2).mean().sqrt())
                                     / scale, 7),
                    "chain_rms": round(float((c[i].float() - ref[i]).pow(2).mean().sqrt())
                                       / scale, 7),
                    "ref_absmax": round(scale, 4),
                }
            st["records"].append(rec)
        return res

    qe._hc_cam_chain = counted(chain, "qwen4_exp._hc_cam_chain")

    def undo():
        qe._hc_cam_chain = orig
        for rec in st["records"]:
            print("HOTHCPF " + json.dumps(rec), flush=True)
        print("HOTHCPF " + json.dumps({"calls": st["calls"]}), flush=True)
        st["records"].clear()

    return undo
