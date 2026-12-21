# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Raon-1-mini MLA decode / verify attention per layer: strix::mla_decode_bf16
against the fork's path it replaces (TritonMLAImpl.forward_mqa: the q concat,
decode_attention_fwd's split-KV stage 1 and reduce, with the 80 splits the
served graphs use at max_model_len 262144) and the floor (each request's
latent cache rows, 1,152 bytes per key, read once at 243 GB/s). 40 heads,
q = [ql_nope 512 | q_pe 64], bf16 cache in 64-key blocks scattered over the
pool, causal verify rows. Times are CUDA-graph replays, median of --iters.

    bench/container/run.sh python bench/kernels/raon_mla_decode.py
    # a side library from bench/model/hot_hip_build.py instead of _C.so:
    bench/container/run.sh python bench/kernels/raon_mla_decode.py \\
        --lib /work/profiles/hot-ab/hip/mla_decode_bf16_<tag>.so
    # a library built with -D RAON_MLA_VERIFY_TILES=3 (48 verify rows a
    # workgroup, as before round 7):
    ... --lib <so> --verify-block-rows 48 --verify-blocks-per-cu 2

Split counts follow the plugin (strix_vllm/models/raon1/decode.py, this checkout's):
48-row workgroups, 2 per CU for plain decode; VERIFY_BLOCK_ROWS (32) and
VERIFY_BLOCKS_PER_CU (3) for verify rows.
"""

import argparse
import json
from pathlib import Path

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
H, LAT, ROPE = 40, 512, 64
ROW_BYTES = (LAT + ROPE) * 2
SCALE = 192**-0.5
FORK_SPLITS = 80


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


def _op(lib: str | None):
    if not lib:
        return torch.ops.strix.mla_decode_bf16
    p = Path(lib).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


def _decode_module():
    """This checkout's models/raon1/decode.py, by path (an image's plugin may
    predate it)."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "python/strix_vllm/models/raon1/decode.py"
    spec = importlib.util.spec_from_file_location("strix_bench_raon1_decode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

    raon1_decode = _decode_module()

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="1x1,4x1,8x1,1x4,2x4,4x4,1x8",
                    help="requests x query tokens per request")
    ap.add_argument("--depths", default="2048,8192,32768,131072")
    ap.add_argument("--max-keys", type=int, default=4 * 131072,
                    help="skip cases whose requests x depth exceed this")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--min-chunk", type=int, default=raon1_decode.MIN_CHUNK)
    ap.add_argument("--blocks-per-cu", type=int, default=raon1_decode.BLOCKS_PER_CU)
    ap.add_argument("--verify-block-rows", type=int, default=raon1_decode.VERIFY_BLOCK_ROWS,
                    help="query rows per workgroup of the library's verify kernel")
    ap.add_argument("--verify-blocks-per-cu", type=int,
                    default=raon1_decode.VERIFY_BLOCKS_PER_CU)
    ap.add_argument("--splits", type=int, default=0, help="force strix splits (0: auto)")
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--lib", help="side library (hot_hip_build.py) instead of _C.so")
    ap.add_argument("--no-fork", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    op = _op(args.lib)
    raon1_decode.set_op(op)
    raon1_decode.MIN_CHUNK = args.min_chunk
    raon1_decode.BLOCKS_PER_CU = args.blocks_per_cu
    raon1_decode.VERIFY_BLOCK_ROWS = args.verify_block_rows
    raon1_decode.VERIFY_BLOCKS_PER_CU = args.verify_blocks_per_cu
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    dev = "cuda"
    bs = args.block_size
    print(f"CUs {cus}, block size {bs}, min_chunk {args.min_chunk}, "
          f"blocks/CU {args.blocks_per_cu}, verify {args.verify_block_rows} rows x "
          f"{args.verify_blocks_per_cu}/CU")
    print(f"{'case':>6} {'depth':>7} {'splits':>6} {'fork us':>9} {'strix us':>9} "
          f"{'floor us':>9} {'x floor':>7}")
    g = torch.Generator(device=dev).manual_seed(0)
    for depth in (int(d) for d in args.depths.split(",")):
        for case in args.cases.split(","):
            reqs, qlen = (int(v) for v in case.split("x"))
            if reqs * depth > args.max_keys:
                continue
            per = -(-depth // bs)
            nblocks = reqs * per + 1
            kv = torch.randn(nblocks, bs, LAT + ROPE, device=dev, generator=g).bfloat16()
            perm = torch.randperm(nblocks, device=dev, generator=g)[: reqs * per]
            table = perm.view(reqs, per).int()
            seq_lens = torch.full((reqs,), depth, dtype=torch.int32, device=dev)
            rows = reqs * qlen
            q = (torch.randn(rows, H, 192, device=dev, generator=g) * 0.6).bfloat16()
            q_nope = (torch.randn(rows, H, LAT, device=dev, generator=g) * 0.6).bfloat16()
            q_pe = q[..., 128:]
            out = torch.empty(rows, H, LAT, dtype=torch.bfloat16, device=dev)
            splits = args.splits or raon1_decode.num_splits(
                reqs, qlen * H, args.max_model_len, cus, *raon1_decode.tile(reqs, qlen)
            )

            def strix_path():
                op(out, None, q_nope, q_pe, kv, seq_lens, table, splits, args.min_chunk,
                   SCALE, True)

            fork_us = float("nan")
            if not args.no_fork:
                o = torch.zeros(rows, H, LAT, dtype=torch.bfloat16, device=dev)
                lse = torch.zeros(rows, H, dtype=torch.float32, device=dev)
                logits = torch.empty(rows, H, FORK_SPLITS, LAT + 1, dtype=torch.float32,
                                     device=dev)
                bt, sl = table, seq_lens
                if qlen > 1:
                    bt = table.repeat_interleave(qlen, 0)
                    off = torch.arange(1 - qlen, 1, device=dev, dtype=torch.int32)
                    sl = (seq_lens.unsqueeze(1) + off).flatten().clamp(min=0)
                cache = kv.unsqueeze(2)
                # Scales made outside capture (the fork makes them with
                # torch.tensor on the host when None).
                one = torch.ones((), dtype=torch.float32, device=dev)

                def fork_path():
                    qc = torch.cat([q_nope, q_pe], -1)
                    decode_attention_fwd(qc, cache, cache[..., :LAT], o, lse, bt, sl,
                                         logits, FORK_SPLITS, SCALE, bs, k_scale=one,
                                         v_scale=one, is_mla=True)

                fork_us = _time(fork_path, args.iters)
            strix_us = _time(strix_path, args.iters)
            floor = reqs * depth * ROW_BYTES / FLOOR_GBS / 1e3
            print(f"{case:>6} {depth:>7} {splits:>6} {fork_us:9.1f} {strix_us:9.1f} "
                  f"{floor:9.1f} {strix_us / floor:7.2f}", flush=True)


if __name__ == "__main__":
    main()
