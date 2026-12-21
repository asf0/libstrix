# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Hyper-connection combine_and_mix (strix_vllm/models/qwen4/exp.py) per site and row
count: the op as served (vllm.strix_hc_combine_and_mix: hc_dec_mix at 1-8
rows, hc_prefill_mix_bf16 from STRIX_HC_PF_MIN_ROWS rows, the chain between)
against the chain it replaces (strix_hc_combine_norm, the down linear on
dense_w8's copy or hipBLASLt, hc_silu, strix_hc_up_gate_mix) and the bytes
floor, on Qwen4-35B-A3B's and Qwen3.8-Flash-Next's shapes, layer sites and
final mixers.

    bench/container/run.sh python bench/kernels/hc_mix.py
    bench/container/run.sh python bench/kernels/hc_mix.py --sites fn,fn-final \\
        --rows 1,4,8,16,64,128,256,511,512,2048,8192

Rows 9 to 511 run hc_prefill_mix_bf16 in the "strix" column here (the floor
is lowered for the run), so the column says where STRIX_HC_PF_MIN_ROWS
should sit: the chain is what serving runs there by default.

Times are CUDA-graph replays, median of --iters, the two arms interleaved
in alternating order; each replay runs the site on --copies copies of the
weights in turn (default 40, Qwen4-35B-A3B's layer count, so a site's
weights are not left in the caches by the previous call, as in a served
step; --copies 1 is one site's weights over and over). The floor is what one site must
move at 243 GB/s: per row the streams read and written (2 x 4C bf16), the
block output read and the block input written (2 x C bf16), plus the down
and up weights once (int8 copies at 1-8 rows, bf16 above). "err" is the
largest difference of the op's block input from the chain's over the
chain's largest value.
"""

import argparse

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
HC = 4
COPIES = 40
# name -> (C, L, down rows); down rows = L: a final mixer.
SITES = {
    "q4": (2048, 256, 272),
    "q4-final": (2048, 256, 256),
    "fn": (2560, 320, 336),
    "fn-final": (2560, 320, 320),
}


def _capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def _time(fns: dict, iters: int) -> dict:
    """Median us per replay of each arm's graph, the arms interleaved and
    their order alternated every iteration (clock and thermal drift over a
    run then falls on both)."""
    graphs = {k: _capture(f) for k, f in fns.items()}
    times = {k: [] for k in graphs}
    keys = list(graphs)
    for i in range(iters):
        for k in keys if i % 2 == 0 else keys[::-1]:
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            times[k].append(start.elapsed_time(end) * 1e3)
    return {k: sorted(t)[len(t) // 2] for k, t in times.items()}


def _weights(c, low, nd, seed):
    from strix_vllm import dense_w8

    gen = torch.Generator("cuda").manual_seed(seed)
    d = HC * c
    nw = (torch.randn(d, generator=gen, device="cuda") * 0.2).bfloat16()
    wd = (torch.randn(nd, d, generator=gen, device="cuda") * d**-0.5).bfloat16()
    wu = (torch.randn(d, low, generator=gen, device="cuda") * low**-0.5).bfloat16()
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    for w in (wd, wu):
        w_q, w_s, group, _ = torch.ops.strix.dense_w8_convert(w, cu)
        dense_w8._BY_WEIGHT[w.data_ptr()] = (w_q, w_s, group, cu)
    return nw, wd, wu


def main() -> None:
    from strix_vllm import dense_w8
    from strix_vllm.models.qwen4 import exp as qwen4_exp

    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--rows", default="1,2,4,8,16,32,64,128,256,511,512,2048,8192")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--copies", type=int, default=COPIES)
    args = ap.parse_args()
    dense_w8.register()
    qwen4_exp._register_hc_up_gate_mix()
    qwen4_exp._register_hc_combine_norm()
    qwen4_exp._register_hc_dec_mix()
    if qwen4_exp._HC_PF_OP is None:
        raise SystemExit("hc_prefill_mix is off (STRIX_DISABLE?) or the op is missing")
    qwen4_exp._HC_PF_MIN_ROWS = 9
    qwen4_exp._HC_PF_ALL = True  # every site's prefill rows on the op
    op = torch.ops.vllm.strix_hc_combine_and_mix
    print(f"{'site':>9} {'rows':>6} {'chain us':>10} {'strix us':>10} {'x':>6} "
          f"{'floor us':>9} {'vs floor':>8} {'path':>8} err")
    for name in args.sites.split(","):
        c, low, nd = SITES[name]
        d = HC * c
        copies = args.copies
        weights = [_weights(c, low, nd, i) for i in range(copies)]
        for rows in (int(r) for r in args.rows.split(",")):
            gen = torch.Generator("cuda").manual_seed(rows)
            res = (torch.randn(rows, d, generator=gen, device="cuda") * 4).bfloat16()
            blk = torch.randn(rows, c, generator=gen, device="cuda").bfloat16()
            prev = torch.randn(rows, low + 16, generator=gen, device="cuda").bfloat16()
            inj = prev[:, low : low + HC]
            outs = {}

            def run(fn, key):
                def go():
                    for nw, wd, wu in weights:
                        outs[key] = fn(res, blk, inj, nw, wd, wu, 1e-6, HC, low)

                return go

            t = _time({"chain": run(qwen4_exp._hc_cam_chain, "chain"),
                       "strix": run(op, "strix")}, args.iters)
            t_chain, t_op = t["chain"] / copies, t["strix"] / copies
            y_c, y_s = outs["chain"][1].float(), outs["strix"][1].float()
            err = float((y_s - y_c).abs().max() / y_c.abs().max())
            wbytes = (1 if rows <= 8 else 2) * (nd * d + d * low)
            floor = (rows * (2 * d + 2 * c) * 2 + wbytes) / (FLOOR_GBS * 1e3)
            path = "dec" if rows <= 8 else "prefill"
            print(f"{name:>9} {rows:>6} {t_chain:10.1f} {t_op:10.1f} {t_chain / t_op:6.2f} "
                  f"{floor:9.1f} {floor / t_op:8.2f} {path:>8} {err:.4f}", flush=True)
        dense_w8._BY_WEIGHT.clear()
        del weights
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
