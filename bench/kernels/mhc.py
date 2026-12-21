# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Raon-1-mini Raon_mHC sites: strix::mhc_post_pre_bf16 (mix of a site and
the next site's route + aggregate + RMSNorm) and mhc_pre_bf16 against the
strix-vllm fork's torch path (amd/mhc.py: route, aggregate, rms_norm_fp32,
mix) and the bytes floor, per row count.

    bench/container/run.sh python bench/kernels/mhc.py
    bench/container/run.sh python bench/kernels/mhc.py --rows 1,4,16,2048,8192

Above 64 rows the ops run the one-pass token kernel; "split us" is the same
fused call on the split path (STRIX_MHC_SPLIT=1, two launches, the mixed
streams read back), and "same" checks both give the same bits (new stream,
coef, branch_in).

--lib (repeatable) puts a side library of mhc_post_pre_bf16 / mhc_pre_bf16
built by bench/model/hot_hip_build.py in place of the built-in op, so an
image without the token kernel times it (strix / pre columns) against its
own split path (split column):

    python bench/model/hot_hip_build.py --op mhc_post_pre_bf16
    python bench/model/hot_hip_build.py --op mhc_pre_bf16
    bench/container/run.sh python bench/kernels/mhc.py --rows 64,512,2048,8192 \\
        --lib /work/profiles/hot-ab/hip/mhc_post_pre_bf16_<tag>.so \\
        --lib /work/profiles/hot-ab/hip/mhc_pre_bf16_<tag>.so

Times are CUDA-graph replays (decode and prefill alike), median of --iters.
The floor is what one site boundary must move at 243 GB/s: the streams read
and the mixed streams written (4 x C bf16 each), read back once by the
aggregate, the branch output read and the branch input written (C bf16),
plus phi (17 x 4C bf16) once. A model step runs 50 site boundaries.
"""

import argparse
import os
import types

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
HIDDEN = 2560


def _site():
    from vllm.models.raon1_mini.amd.mhc import RaonMHC

    cfg = types.SimpleNamespace(
        raon_mhc_streams=4,
        hidden_size=HIDDEN,
        raon_mhc_selector_eps=1e-5,
        raon_mhc_post_factor=2.0,
    )
    site = RaonMHC(cfg)
    with torch.no_grad():
        site.phi.normal_(0, 0.01)
        site.alpha.uniform_(0.5, 1.5)
        site.bias.normal_()
        site.eta.normal_()
    site = site.cuda()
    site.process_weights_after_loading()
    norm = types.SimpleNamespace(
        weight=(torch.rand(HIDDEN, device="cuda") + 0.5).bfloat16(), eps=1e-5
    )
    return site, norm


def _time(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    from strix_vllm.models.raon1 import mini as raon1_mini
    from vllm.models.raon1_mini.amd.mhc import mhc_aggregate, mhc_mix, rms_norm_fp32

    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,4,8,16,64,512,2048,8192")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--lib", action="append", default=[],
                    help="side library (hot_hip_build.py) replacing its strix op")
    args = ap.parse_args()
    for lib in args.lib:
        import json
        from pathlib import Path

        meta = json.loads(Path(lib).with_suffix(".so.json").read_text())
        torch.ops.load_library(lib)
        op = getattr(getattr(torch.ops, meta["namespace"]), meta["op"])
        setattr(torch.ops.strix, meta["op"], op)
        print(f"strix::{meta['op']} -> {Path(lib).name}")
    site, norm = _site()
    prev, _ = _site()
    print(
        f"{'rows':>6} {'stock us':>10} {'strix us':>10} {'pre us':>9} {'split us':>9} "
        f"{'floor us':>9} {'x':>6} {'vs floor':>8} same"
    )
    for rows in (int(r) for r in args.rows.split(",")):
        stream = torch.randn(rows, 4, HIDDEN, device="cuda").bfloat16()
        branch_out = torch.randn(rows, HIDDEN, device="cuda").bfloat16()
        h_pre, h_post, h_res = prev.route(stream.view(rows, -1))
        coef = torch.cat([h_pre, h_post, h_res.reshape(rows, -1)], 1).contiguous()

        def stock():
            mixed = mhc_mix(stream.float(), branch_out, h_post, h_res, stream.dtype)
            hp, _, _ = site.route(mixed.view(rows, -1))
            rms_norm_fp32(
                mhc_aggregate(mixed.float(), hp, mixed.dtype), norm.weight, norm.eps
            )

        def fused():
            raon1_mini.mhc_post_pre(stream, branch_out, coef, site, norm)

        def pre():
            raon1_mini.mhc_pre(stream, site, norm)

        t_stock = _time(stock, args.iters)
        t_strix = _time(fused, args.iters)
        t_pre = _time(pre, args.iters)
        out = raon1_mini.mhc_post_pre(stream, branch_out, coef, site, norm)
        out_pre = raon1_mini.mhc_pre(stream, site, norm)
        os.environ["STRIX_MHC_SPLIT"] = "1"
        try:
            t_split = _time(fused, args.iters)
            ref = raon1_mini.mhc_post_pre(stream, branch_out, coef, site, norm)
            ref_pre = raon1_mini.mhc_pre(stream, site, norm)
        finally:
            os.environ.pop("STRIX_MHC_SPLIT")
        same = all(torch.equal(a, b) for a, b in zip((*out, *out_pre), (*ref, *ref_pre)))
        nbytes = rows * HIDDEN * 2 * (4 * 3 + 2) + 17 * 4 * HIDDEN * 2
        floor = nbytes / FLOOR_GBS / 1e3
        print(
            f"{rows:6d} {t_stock:10.1f} {t_strix:10.1f} {t_pre:9.1f} {t_split:9.1f} "
            f"{floor:9.1f} {t_stock / t_strix:6.2f} {t_strix / floor:8.2f} "
            f"{'yes' if same else 'NO'}"
        )


if __name__ == "__main__":
    main()
