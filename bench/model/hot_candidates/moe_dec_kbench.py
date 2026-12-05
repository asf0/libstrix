# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of the FP8 routed-expert decode (strix::moe_decode, mode
fp8_raw) on the engine's own expert weights; the engine's output is
unchanged.

At patch time, for each token count in `tokens` (default 1;4): every MoE
layer gets top-8 routings of distinct random experts per token (seeded), and
one CUDA graph runs the w13 call (silu fused) of every layer, another the w2
call of every layer, as StrixFp8Experts' decode path does (strix_vllm.moe.
_run_decode). Median of 5 replays: us per layer per kernel, and GB/s against
the bytes of the experts touched (rows of the padded pitch actually read: N
rows x K bytes per expert, plus block scales). `lib` adds the same op from a
side library (its outputs are compared with the built-in's: max abs diff).
`ref=1` also compares every kernel's layer-0 outputs with an fp32 reference
(dequantized experts, fp32 products; w2 fed the built-in's w13 output):
relative error ||out - ref|| / ||ref||. One `HOTMOED {json}` line per token
count and kernel.

    --arm kb=bench/model/hot_candidates/moe_dec_kbench.py:tokens=1;4
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"tokens": None, "lib": None, "top_k": None, "ref": None}
RECAPTURE_ONLY = True


def _layers(torch):
    from _runner import model_runner

    out = []
    for mod in model_runner().get_model().modules():
        w13 = getattr(mod, "w13_weight", None)
        w2 = getattr(mod, "w2_weight", None)
        if not isinstance(w13, torch.Tensor) or w13.dtype != torch.float8_e4m3fn:
            continue
        s13 = getattr(mod, "w13_weight_scale_inv", None)
        if s13 is None:
            s13 = getattr(mod, "w13_weight_scale", None)
        s2 = getattr(mod, "w2_weight_scale_inv", None)
        if s2 is None:
            s2 = getattr(mod, "w2_weight_scale", None)
        out.append((w13, s13.float().contiguous(), w2, s2.float().contiguous()))
    return out


def _graph_us(torch, fn, per):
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
        times.append(a.elapsed_time(b) * 1000.0 / per)
    del g
    return sorted(times)[2]


def _reference(torch, w13, s13, w2, s2, ids, x, tw, a2):
    """fp32 w13 (silu-gated) and w2 (times the routing weight) of every slot."""
    def deq(w, s, e):
        n, k = w.shape[1:]
        return (w[e].float().view(n // 128, 128, k // 128, 128)
                * s[e].view(n // 128, 1, k // 128, 1)).view(n, k)

    flat = ids.flatten().tolist()
    top_k = ids.size(1)
    r13, r2 = [], []
    for slot, e in enumerate(flat):
        xa = x[slot // top_k].float()
        h = deq(w13, s13, e) @ xa
        g, u = h.chunk(2)
        r13.append(torch.nn.functional.silu(g) * u)
        r2.append((deq(w2, s2, e) @ a2[slot]) * tw[slot])
    return torch.stack(r13), torch.stack(r2)


def patch(tokens=None, lib=None, top_k=None, ref=None):
    import torch
    from hot_swap_ext import counted
    from strix_vllm import moe

    layers = _layers(torch)
    if not layers:
        raise RuntimeError("moe_dec_kbench: no FP8 expert layers")
    top_k = int(top_k or 8)
    ops = [("builtin", torch.ops.strix.moe_decode)]
    if lib:
        from _hip import load

        meta, packet, _ = load(lib)
        ops.append((Path(lib).stem, packet))
    gen = torch.Generator(device="cpu").manual_seed(0)
    nl = len(layers)
    e, n13, k13 = layers[0][0].shape
    n2, k2 = layers[0][2].shape[1:]
    for t in [int(x) for x in str(tokens or "1;4").replace("|", ";").split(";") if x]:
        ids = [torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(t)])
               .to(torch.int32).cuda().contiguous() for _ in range(nl)]
        x = torch.randn(t, k13, device="cuda", dtype=torch.bfloat16)
        tw = torch.rand(t * top_k, device="cuda", dtype=torch.float32)
        slots = t * top_k
        touched = sum(int(i.unique().numel()) for i in ids) / nl
        b13 = touched * (n13 * k13 + layers[0][1][0].numel() * 4)
        b2 = touched * (n2 * k2 + layers[0][3][0].numel() * 4)
        outs = {}
        for name, op in ops:
            c2 = [torch.empty(slots, n13 // 2, device="cuda", dtype=torch.float16) for _ in range(nl)]
            c3 = [torch.empty(slots, n2, device="cuda", dtype=torch.bfloat16) for _ in range(nl)]

            def w13_all(op=op, c2=c2):
                for (w13, s13, _, _), i, c in zip(layers, ids, c2):
                    op(c, x, w13, s13, i, None, top_k, "fp8_raw", "silu")

            def w2_all(op=op, c2=c2, c3=c3):
                for (_, _, w2, s2), i, a, c in zip(layers, ids, c2, c3):
                    op(c, a, w2, s2, i, tw, 1, "fp8_raw", "none")

            try:
                u13 = _graph_us(torch, w13_all, nl)
                u2 = _graph_us(torch, w2_all, nl)
                torch.cuda.synchronize()
                outs[name] = (c2[0].float(), c3[0].float())
                rec = {"kernel": name, "tokens": t, "layers": nl, "experts_touched": touched,
                       "w13_us": round(u13, 2), "w13_gbs": round(b13 / u13 / 1e3, 1),
                       "w2_us": round(u2, 2), "w2_gbs": round(b2 / u2 / 1e3, 1),
                       "sum_us_per_step": round((u13 + u2) * nl, 1)}
                if ref:
                    w13, s13, w2, s2 = layers[0]
                    r13, r2 = _reference(torch, w13, s13, w2, s2, ids[0], x, tw,
                                         outs["builtin"][0] if "builtin" in outs else c2[0].float())
                    rec["w13_rel_fp32"] = float((c2[0].float() - r13).norm() / r13.norm())
                    rec["w2_rel_fp32"] = float((c3[0].float() - r2).norm() / r2.norm())
                if name != "builtin" and "builtin" in outs:
                    r13, r2 = outs["builtin"]
                    rec["w13_maxdiff"] = float((outs[name][0] - r13).abs().max())
                    rec["w2_maxdiff"] = float((outs[name][1] - r2).abs().max())
            except Exception as ex:
                torch.cuda.synchronize()
                rec = {"kernel": name, "tokens": t, "error": repr(ex)[:300]}
            print("HOTMOED " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    orig = moe._run_decode
    moe._run_decode = counted(orig, name="moe._run_decode")

    def undo() -> None:
        moe._run_decode = orig

    return undo
