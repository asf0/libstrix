# SPDX-License-Identifier: GPL-3.0-only
"""ReplaySSM commit: strix gdn_recoverssm_commit against the Triton chain it
replaces (strix_vllm.gdn_recoverssm with its HIP path off: the fork's plan and
conv kernels and _commit_gdn_state_kernel), at the served KV cache groups
(Qwen3.6-35B-A3B: 10 GDN layers, 16 key / 32 value heads, conv dim 8192;
Qwen3.8-27B: 16 layers, 16 / 48, 10240; three groups a step), windows of 8
tokens, every request committing `--accepted` tokens.

    bench/container/run.sh python bench/kernels/gdn_recoverssm_commit.py
    bench/container/run.sh python bench/kernels/gdn_recoverssm_commit.py --accepted 4 --align

Two timings per configuration:
- graph: one commit per group, `sets` independent groups in turn (a working
  set of at least 256 MB, so a replay does not find the previous one's states
  in the 32 MB of last-level cache), captured in a CUDA graph; us per commit.
- eager: the same commits called from Python with no graph, as the runner
  calls them after sampling; us per commit, host launch cost included.
The floor is the bytes a commit must move (each state read and written, the
accepted records read, the conv history read and written) at the copy
bandwidth measured in the same run (a graph of copy_ between two 512 MB
buffers, read + write bytes over time).
"""

import argparse
import math
import time

import torch

D = 128
SPEC = 8
CONV_LEN = 3 + SPEC - 1
GEOMETRY = {"35b": (16, 32, 8192, 10), "27b": (16, 48, 10240, 16)}


class Layer:
    def __init__(self, kv_cache):
        self.kv_cache = kv_cache


def carve(raw, h, hv, conv_dim, state_dtype):
    blocks = raw.shape[0]
    views, off = [], 0
    for dtype, shape in (
        (torch.bfloat16, (CONV_LEN, conv_dim)),
        (state_dtype, (hv, D, D)),
        (torch.float32, (hv, SPEC, D)),
        (torch.float32, (h, SPEC, D)),
        (torch.float32, (hv, SPEC)),
    ):
        nbytes = math.prod(shape) * dtype.itemsize
        views.append(raw[:, off : off + nbytes].view(dtype).view(blocks, *shape))
        off += (nbytes + 255) // 256 * 256
    return views, off


def make_group(h, hv, conv_dim, layers, blocks, state_dtype):
    _, page = carve(torch.empty(1, 1 << 30, dtype=torch.uint8, device="meta"), h, hv, conv_dim,
                    state_dtype)
    out = []
    for _ in range(layers):
        raw = torch.empty(blocks, page, dtype=torch.uint8, device="cuda")
        views, _ = carve(raw, h, hv, conv_dim, state_dtype)
        conv, state, corr, key, decay = views
        conv.normal_()
        state.normal_(std=0.1)
        corr.normal_(std=0.01)
        key.normal_(std=D**-0.5)
        decay.uniform_(0.97, 1.0)
        out.append(Layer(views))
    return out


def graph_us(fns, iters):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns:
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters / len(fns)


def eager_us(fns, iters):
    for f in fns:
        f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        for f in fns:
            f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e6 / iters / len(fns)


def copy_bandwidth():
    n = 512 << 20
    a = torch.empty(n, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    us = graph_us([lambda: b.copy_(a)], 20)
    return 2 * n / us / 1e3  # GB/s


def metadata(batch, accepted, align):
    dev = "cuda"
    m = dict(
        num_accepted_tokens=torch.full((batch,), accepted, dtype=torch.int32, device=dev),
        state_indices=torch.arange(1, batch + 1, dtype=torch.int32, device=dev),
        query_start_loc=torch.arange(0, (batch + 1) * SPEC, SPEC, dtype=torch.int32,
                                     device=dev),
        request_indices=None,
    )
    if align:
        # The state moves to a new block (the window ends in the next one), no
        # boundary crossed before it: the same bytes as an in-place commit.
        bs = 64
        table = torch.zeros(batch, 2, dtype=torch.int32, device=dev)
        table[:, 0] = m["state_indices"]
        table[:, 1] = m["state_indices"] + batch
        m.update(block_table=table,
                 num_computed_tokens=torch.full((batch,), bs, dtype=torch.int32, device=dev),
                 mamba_block_size=bs)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--accepted", type=int, default=SPEC)
    p.add_argument("--align", action="store_true")
    p.add_argument("--batches", default="1,4,8")
    p.add_argument("--state-dtype", default="float32", choices=("float32", "bfloat16"))
    p.add_argument("--iters", type=int, default=20)
    a = p.parse_args()
    import strix  # noqa: F401
    from strix_vllm import gdn_recoverssm as live
    from strix_vllm import gdn_recoverssm_hip as hipmod

    hipmod.register()
    assert hipmod.enabled(), "torch.ops.strix.gdn_recoverssm_commit missing or disabled"
    state_dtype = getattr(torch, a.state_dtype)
    bw = copy_bandwidth()
    print(f"copy bandwidth {bw:.0f} GB/s (read + write); accepted {a.accepted}, "
          f"{'align' if a.align else 'plain'} mode, {a.state_dtype} state", flush=True)
    for name, (h, hv, conv_dim, layers) in GEOMETRY.items():
        for batch in map(int, a.batches.split(",")):
            blocks = 2 * batch + 1 if a.align else batch + 1
            es = state_dtype.itemsize
            moved = layers * batch * (
                2 * hv * D * D * es
                + min(a.accepted, SPEC) * (hv * D + h * D + hv) * 4
                + 2 * conv_dim * 3 * 2
            )
            page = carve(torch.empty(1, 1 << 30, dtype=torch.uint8, device="meta"), h, hv,
                         conv_dim, state_dtype)[1]
            per_set = layers * blocks * page
            sets = max(2, min(8, math.ceil((256 << 20) / per_set)))
            meta = metadata(batch, a.accepted, a.align)
            ctxs = []
            for _ in range(sets):
                ctx = live.GDNRecoverSSMCommitContext.create(
                    make_group(h, hv, conv_dim, layers, blocks, state_dtype),
                    spec_query_len=SPEC, max_num_reqs=16)
                assert ctx.hip
                ctxs.append(ctx)
            fns = [lambda c=c, m=meta: c.commit(**m) for c in ctxs]
            res = {}
            for label, hip, rows in (("triton", False, 32), ("hip32", True, 32),
                                     ("hip64", True, 64)):
                for c in ctxs:
                    c.hip = hip
                hipmod.ROWS = rows
                res[label] = (graph_us(fns, a.iters), eager_us(fns, a.iters))
            hipmod.ROWS = 32
            floor = moved / bw / 1e3
            line = f"{name} b{batch}: floor {floor:7.1f} us ({moved / 1e6:6.1f} MB)"
            for label, (g, e) in res.items():
                line += (f" | {label} {g:7.1f} us graph ({moved / g / 1e3:4.0f} GB/s, "
                         f"{floor / g * 100:3.0f} % of floor) {e:7.1f} us eager")
            tri, best = res["triton"][0], min(res["hip32"][0], res["hip64"][0])
            line += f" | x{tri / best:4.2f}; 3 groups a step: {3 * tri / 1e3:.2f} -> {3 * best / 1e3:.2f} ms"
            print(line, flush=True)
            del ctxs, fns
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
