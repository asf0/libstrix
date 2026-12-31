# SPDX-License-Identifier: GPL-3.0-only
"""libstrix moe_decode (FP8 experts with both GEMMs raw, mode fp8_raw; int4
experts at the Qwen3.8-Flash-Next shapes, mode w4; <= 16 tokens) against the
paths it replaces: the strix expert GEMMs over moe_align_block_size
(moe_gemm_fp8_raw, moe_gemm_w4a16, with the tiles strix_vllm/moe.py picks) and
vLLM's Triton fused_experts. Whole expert block per call: both GEMMs, the
fused activation and moe_sum (and moe_align for the GEMM path).

int4 (--model flash-next-w4, Qwen3.8-Flash-Next AWQ: E 512, top-10, hidden
2560, inter 640, group 128): "decode" is moe_decode mode "w4" (the
moe_w4a16_decode route, the streaming kernel) with its w13 and w2 launches
timed alone; "gemm" is moe_gemm_w4a16 on wna16_blocks' tile, with g13
(moe_align_block_size + w13) and g2 (w2) timed alone. Its check line adds
each path's max |d| against an fp32 reference on the dequantized weights, the
arithmetic all approximate; they are not bitwise equal (different summation
orders). STRIX_MOE_W4_DECODE_TB caps the decode kernel's token width for a
sweep (1, 2 or 4).

Each token picks top-k random distinct experts; 16 routings per graph, so
consecutive calls touch different experts and the weights stream from DRAM
(all E experts are allocated: 0.8-1.5 GB, far past the 32 MB cache). Timed
under CUDA graphs. floor = the expert bytes a call touches at 243 GB/s; the
x columns are time / floor. The first routing's outputs are compared with the
strix GEMM path (max |d|, cosine).

    bench/container/run.sh python bench/kernels/moe_decode.py              # all
    bench/container/run.sh python bench/kernels/moe_decode.py --model qwen3.6-fp8
    STRIX_BENCH_TOKENS=1,2,3,4,5,8,16 ... --model flash-next-w4
    STRIX_MOE_W4_DECODE_TB=1 ... --model flash-next-w4
"""

import argparse
import os

import strix  # loads torch.ops.strix and strix._C
import torch
FP8_ROW_PAD = strix._C.MOE_FP8_ROW_PAD  # strix::moe_pad_fp8_rows' row padding (bytes)
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

dev = torch.device("cuda")
READ_GBPS = 243.0
SETS = 16

# name: experts, top-k, hidden, moe inter, activation, weights, FP8 scheme.
MODELS = {
    "qwen3.6-fp8": {
        "e": 256,
        "top_k": 8,
        "h": 2048,
        "i": 512,
        "act": "silu",
        "fmt": "fp8",
        "scheme": "block",
    },
    "flash-next-w4": {
        "e": 512,
        "top_k": 10,
        "h": 2560,
        "i": 640,
        "act": "silu",
        "fmt": "w4",
        "group": 128,
    },
    "flash-next-w4-g32": {
        "e": 512,
        "top_k": 10,
        "h": 2560,
        "i": 640,
        "act": "silu",
        "fmt": "w4",
        "group": 32,
    },
}


def dequant_w4(w, s, group):
    """uint8 [N, K/2] (k = 2j low nibble, 2j + 1 high, q + 8) and scales
    [N, K/group] -> fp32 [N, K]."""
    lo = (w & 0xF).to(torch.float32) - 8
    hi = (w >> 4).to(torch.float32) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(w.size(0), -1)
    return q * s.float().repeat_interleave(group, dim=1)


def reference_w4(m, x, w1, w2, s1, s2, ids, tw):
    """fp32 expert block on the dequantized weights (silu(g) * u, routing
    weights on the w2 output)."""
    group, i = m["group"], m["i"]
    out = torch.zeros(x.size(0), m["h"], device=dev)
    for t in range(x.size(0)):
        for j in range(ids.size(1)):
            e = int(ids[t, j])
            gu = dequant_w4(w1[e], s1[e], group) @ x[t].float()
            g, u = gu[:i], gu[i:]
            hmid = g / (1 + torch.exp(-g)) * u
            out[t] += tw[t, j].float() * (dequant_w4(w2[e], s2[e], group) @ hmid)
    return out


def graph_us(calls) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls:
            c()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(10):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / (10 * len(calls)) * 1e3


def make_weights(m):
    e, h, i = m["e"], m["h"], m["i"]
    torch.manual_seed(0)
    if m["fmt"] == "w4":
        g = m["group"]
        w1 = torch.randint(0, 256, (e, 2 * i, h // 2), device=dev, dtype=torch.uint8)
        w2 = torch.randint(0, 256, (e, h, i // 2), device=dev, dtype=torch.uint8)
        s1 = (torch.rand(e, 2 * i, h // g, device=dev) * 4e-3 + 1e-3).to(torch.bfloat16)
        s2 = (torch.rand(e, h, i // g, device=dev) * 4e-3 + 1e-3).to(torch.bfloat16)
        return w1, w2, s1, s2, 0.5 + 2.0 / g

    def fp8(n, k):
        w = torch.empty(
            e,
            n,
            k + (FP8_ROW_PAD if k % 512 == 0 else 0),
            device=dev,
            dtype=torch.float8_e4m3fn,
        )
        for j in range(0, e, 16):  # in slices: a float32 copy of all would be GBs
            w[j : j + 16] = (
                (torch.randn(min(16, e - j), n, w.size(2), device=dev) * 40)
                .clamp(-448, 448)
                .to(torch.float8_e4m3fn)
            )
        if m["scheme"] == "block":
            s = torch.rand(e, n // 128, k // 128, device=dev) * 2e-4 + 2e-5
        else:
            s = torch.rand(e, n, device=dev) * 2e-4 + 2e-5
        return w[:, :, :k], s

    w1, s1 = fp8(2 * i, h)
    w2, s2 = fp8(h, i)
    return w1, w2, s1, s2, 1


def run(m, w1, w2, s1, s2, wb, tokens):
    e, top_k, h, i, act = m["e"], m["top_k"], m["h"], m["i"], m["act"]
    slots = tokens * top_k
    routes = []
    for _ in range(SETS):
        ids = torch.stack(
            [torch.randperm(e, device=dev)[:top_k] for _ in range(tokens)]
        )
        tw = torch.rand(tokens, top_k, device=dev)
        tw = tw / tw.sum(-1, keepdim=True)
        routes.append(
            (ids.to(torch.int32).contiguous(), tw, tw.reshape(-1).contiguous())
        )
    experts = sum(r[0].unique().numel() for r in routes) / SETS
    gb = experts * (2 * i * h + h * i) * wb / 1e9
    floor = gb / READ_GBPS * 1e6

    w4 = m["fmt"] == "w4"
    mode = "w4" if w4 else "fp8_raw"
    inter = torch.bfloat16 if w4 else torch.float16

    x = torch.randn(tokens, h, device=dev, dtype=torch.bfloat16)
    out_new = torch.empty(tokens, h, device=dev, dtype=torch.bfloat16)
    out_cur = torch.empty(tokens, h, device=dev, dtype=torch.bfloat16)
    c2 = torch.empty(slots, i, device=dev, dtype=inter)
    c3 = torch.empty(slots, h, device=dev, dtype=torch.bfloat16)
    g2 = torch.empty(slots, i, device=dev, dtype=inter)
    g3 = torch.empty(slots, h, device=dev, dtype=torch.bfloat16)

    def new_w13(ids):
        torch.ops.strix.moe_decode(c2, x, w1, s1, ids, None, top_k, mode, act)

    def new_w2(ids, twf):
        torch.ops.strix.moe_decode(c3, c2, w2, s2, ids, twf, 1, mode, "none")

    def new_block(ids, twf):
        new_w13(ids)
        new_w2(ids, twf)
        ops.moe_sum(c3.view(tokens, top_k, h), out_new)

    if w4:
        bm, bn = torch.ops.strix.moe_wna16_blocks(tokens, 2 * i, h)
    else:
        bm, bn = torch.ops.strix.moe_fp8_raw_blocks(tokens, 2 * i, h)

    def cur_block(ids, twf):
        sorted_ids, expert_ids, num_post = moe_align_block_size(ids, bm, e)
        if w4:
            g = m["group"]
            torch.ops.strix.moe_gemm_w4a16(
                g2, x, w1, s1, sorted_ids, expert_ids, num_post, None, top_k, bm, bn, True,
                act, g,
            )
            torch.ops.strix.moe_gemm_w4a16(
                g3, g2, w2, s2, sorted_ids, expert_ids, num_post, twf, 1, bm, bn, False,
                "silu", g,
            )
        else:
            gemm = torch.ops.strix.moe_gemm_fp8_raw
            gemm(
                g2,
                x.to(torch.float16),
                w1,
                s1,
                sorted_ids,
                expert_ids,
                num_post,
                None,
                top_k,
                bm,
                bn,
                True,
                act,
            )
            gemm(
                g3,
                g2,
                w2,
                s2,
                sorted_ids,
                expert_ids,
                num_post,
                twf,
                1,
                bm,
                bn,
                False,
                "silu",
            )
        ops.moe_sum(g3.view(tokens, top_k, h), out_cur)

    def triton_block(ids, tw):
        if w4:
            return fused_experts_impl(
                x, w1, w2, tw, ids, activation=act, use_int4_w4a16=True, w1_scale=s1,
                w2_scale=s2, block_shape=[0, m["group"]],
            )
        kw = {"use_fp8_w8a8": True, "w1_scale": s1, "w2_scale": s2}
        if m["scheme"] == "block":
            kw["block_shape"] = [128, 128]
        else:
            kw.update(
                per_channel_quant=True,
                w1_scale=s1.unsqueeze(-1),
                w2_scale=s2.unsqueeze(-1),
            )
        return fused_experts_impl(x, w1, w2, tw, ids, activation=act, **kw)

    ids0, _tw0, twf0 = routes[0]
    if w4:
        ref = reference_w4(m, x, w1, w2, s1, s2, ids0, _tw0)
        return run_w4(m, routes, floor, experts, tokens, new_block, new_w13, new_w2, cur_block,
                      triton_block, out_new, out_cur, ref, ids0, twf0, x, w1, w2, s1, s2, bm, bn,
                      g2, g3)
    new_block(ids0, twf0)
    cur_block(ids0, twf0)
    torch.cuda.synchronize()
    diff = (out_new.float() - out_cur.float()).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        out_new.float().flatten(), out_cur.float().flatten(), 0
    ).item()
    ref_note = ""
    t_new = graph_us([lambda r=r: new_block(r[0], r[2]) for r in routes])
    t_cur = graph_us([lambda r=r: cur_block(r[0], r[2]) for r in routes])
    try:
        t_tri = graph_us([lambda r=r: triton_block(r[0], r[1]) for r in routes])
    except Exception as ex:  # noqa: BLE001  (stock FP8 Triton may not cover a shape)
        print(f"  triton failed: {type(ex).__name__}: {ex}"[:160])
        t_tri = float("nan")
    t_w13 = graph_us([lambda r=r: new_w13(r[0]) for r in routes])
    t_w2 = graph_us([lambda r=r: new_w2(r[0], r[2]) for r in routes])
    print(
        f"{tokens:>6} {experts:>7.1f} {floor:>7.1f} {t_new:>8.1f} {t_new / floor:>5.2f}x "
        f"{t_cur:>8.1f} {t_cur / floor:>5.2f}x {t_tri:>8.1f} {t_tri / floor:>5.2f}x "
        f"{t_w13:>7.1f} {t_w2:>7.1f}  max|d| {diff:.3g} cos {cos:.6f}{ref_note}",
        flush=True,
    )


def run_w4(m, routes, floor, experts, tokens, new_block, new_w13, new_w2, cur_block,
           triton_block, out_new, out_cur, ref, ids0, twf0, x, w1, w2, s1, s2, bm, bn, g2, g3):
    """One line per token count: the decode kernel (block, x floor, w13, w2),
    the GEMM path (block, x floor, g13 = align + w13, g2 = w2) and Triton."""
    e, top_k, act, group = m["e"], m["top_k"], m["act"], m["group"]
    scale = ref.abs().max().item()
    new_block(ids0, twf0)
    torch.cuda.synchronize()
    errs = [f"decode {(out_new.float() - ref).abs().max().item() / scale:.2e}"]
    t_blk = graph_us([lambda r=r: new_block(r[0], r[2]) for r in routes])
    t13 = graph_us([lambda r=r: new_w13(r[0]) for r in routes])
    t2 = graph_us([lambda r=r: new_w2(r[0], r[2]) for r in routes])
    cols = [f"{t_blk:>8.1f} {t_blk / floor:>5.2f}x {t13:>7.1f} {t2:>7.1f}"]
    cur_block(ids0, twf0)
    torch.cuda.synchronize()
    errs.append(f"gemm {(out_cur.float() - ref).abs().max().item() / scale:.2e}")
    t_cur = graph_us([lambda r=r: cur_block(r[0], r[2]) for r in routes])
    aligned = [moe_align_block_size(r[0], bm, e) for r in routes]

    def g13(r, a):
        sorted_ids, expert_ids, num_post = moe_align_block_size(r[0], bm, e)
        torch.ops.strix.moe_gemm_w4a16(g2, x, w1, s1, sorted_ids, expert_ids, num_post, None,
                                       top_k, bm, bn, True, act, group)

    def gw2(r, a):
        torch.ops.strix.moe_gemm_w4a16(g3, g2, w2, s2, a[0], a[1], a[2], r[2], 1, bm, bn, False,
                                       "silu", group)

    t_g13 = graph_us([lambda r=r, a=a: g13(r, a) for r, a in zip(routes, aligned)])
    t_g2 = graph_us([lambda r=r, a=a: gw2(r, a) for r, a in zip(routes, aligned)])
    try:
        t_tri = graph_us([lambda r=r: triton_block(r[0], r[1]) for r in routes])
    except Exception as ex:  # noqa: BLE001
        print(f"  triton failed: {type(ex).__name__}: {ex}"[:160])
        t_tri = float("nan")
    print(
        f"{tokens:>6} {experts:>7.1f} {floor:>7.1f} " + " ".join(cols)
        + f" {t_cur:>8.1f} {t_cur / floor:>5.2f}x {t_g13:>7.1f} {t_g2:>7.1f}"
        + f" {t_tri:>8.1f} {t_tri / floor:>5.2f}x  vs fp32 ref rel " + ", ".join(errs),
        flush=True,
    )


def w4_header():
    head = f"{'tokens':>6} {'experts':>7} {'floor':>7} "
    head += f"{'decode':>8} {'':>6} {'w13':>7} {'w2':>7} "
    return head + f"{'gemm':>8} {'':>6} {'g13':>7} {'g2':>7} {'triton':>8} {'':>6}  check"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), action="append")
    args = ap.parse_args()
    tokens = [
        int(t) for t in os.environ.get("STRIX_BENCH_TOKENS", "1,2,4,8,16").split(",")
    ]
    for name in args.model or ["qwen3.6-fp8", "flash-next-w4"]:
        m = MODELS[name]
        w1, w2, s1, s2, wb = make_weights(m)
        print(
            f"\n{name}: E={m['e']} top-{m['top_k']} w13 {2 * m['i']}x{m['h']} "
            f"w2 {m['h']}x{m['i']} {m['fmt']} {m.get('scheme', '')}"
            + (f"group {m['group']}" if m["fmt"] == "w4" else ""),
            flush=True,
        )
        if m["fmt"] == "w4":
            print(w4_header(), flush=True)
        else:
            print(
                f"{'tokens':>6} {'experts':>7} {'floor':>7} {'decode':>8} {'':>6} "
                f"{'gemm':>8} {'':>6} {'triton':>8} {'':>6} {'w13':>7} {'w2':>7}  check",
                flush=True,
            )
        for t in tokens:
            run(m, w1, w2, s1, s2, wb, t)
        del w1, w2, s1, s2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
