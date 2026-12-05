# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of a compressed-tensors W8A8 int8 model's decode GEMMs on the
engine's own weights; the engine's output is unchanged.

Dense (StrixW8A8LinearKernel layers), per (N, K) shape and row count in
`rows` (default 1;4): one CUDA graph runs the call of every layer of that
shape on
- `wmma`: strix::w8a8_wmma_gemm (the baseline at every row count),
- `skinny`: strix::w8a16_skinny_gemm on the same bytes (bf16 scales),
- `skinny_pad`, `wmma_pad`, `stream_pad`: the same on a copy with the row
  stride off the 1 KiB multiple,
- `stream`: strix::w8a16_stream_gemm on the same bytes.
Median of 5 replays: us per call and GB/s against N x K bytes.

Experts (`moe=1`, default on), per token count: every int8 MoE layer gets
top-8 routings of distinct random experts per token, and one graph runs the
w13 (silu) moe_w8a8_decode call of every layer, another the w2 call, as
StrixInt8Experts._apply_decode does: us per layer and GB/s against the bytes
of the experts touched. `lib=` adds moe_w8a8_decode from a side library
(outputs compared with the built-in: max abs diff).

One `HOTW8KB {json}` line per record.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"rows": None, "moe": None, "lib": None, "dense": None, "blas": None,
          "only": None, "cfgs": None}
RECAPTURE_ONLY = True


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


def patch(rows=None, moe=None, lib=None, dense=None, blas=None, only=None, cfgs=None):
    import torch
    from _runner import model_runner
    from hot_swap_ext import counted
    from vllm.utils.platform_utils import num_compute_units

    cu = num_compute_units()
    model = model_runner().get_model()
    row_list = [int(x) for x in str(rows or "1;4").replace("|", ";").split(";") if x]
    ns = torch.ops.strix

    if int(dense if dense is not None else 1):
        by_shape = defaultdict(list)
        for name, mod in model.named_modules():
            k = getattr(getattr(mod, "scheme", None), "kernel", None)
            if k is None or type(k).__name__ != "StrixW8A8LinearKernel" or not k._strix:
                continue
            by_shape[tuple(mod.weight.shape)].append(mod)
        tot = defaultdict(float)
        for (n, kk), mods in sorted(by_shape.items()):
            ws = [m.weight for m in mods]
            s32 = [m.weight_scale.reshape(-1).float().contiguous() for m in mods]
            sbf = [s.to(torch.bfloat16) for s in s32]
            pads = []
            if kk % 1024 == 0:
                for w in ws:
                    buf = torch.empty((n, kk + 128), dtype=torch.uint8, device=w.device)
                    buf[:, :kk].copy_(w)
                    pads.append(buf[:, :kk])
            for r in row_list:
                x = torch.randn(r, kk, device="cuda", dtype=torch.bfloat16)
                variants = {
                    "wmma": lambda: [ns.w8a8_wmma_gemm(w, x, s) for w, s in zip(ws, s32)],
                    "skinny": lambda: [ns.w8a16_skinny_gemm(w, x, s, None, cu, 0) for w, s in zip(ws, sbf)],
                    "stream": lambda: [ns.w8a16_stream_gemm(x, w, s, None, 0, -1) for w, s in zip(ws, sbf)],
                }
                if pads:
                    variants["wmma_pad"] = lambda: [ns.w8a8_wmma_gemm(w, x, s) for w, s in zip(pads, s32)]
                    variants["skinny_pad"] = lambda: [ns.w8a16_skinny_gemm(w, x, s, None, cu, 0) for w, s in zip(pads, sbf)]
                    variants["stream_pad"] = lambda: [ns.w8a16_stream_gemm(x, w, s, None, 0, -1) for w, s in zip(pads, sbf)]
                if r > 8:
                    variants.pop("skinny", None)
                    variants.pop("skinny_pad", None)
                if r > 64:
                    variants.pop("stream", None)
                    variants.pop("stream_pad", None)
                if int(blas or 0) and r > 64:
                    # hipBLASLt on a bf16 copy of q * s (what the FP8 path does
                    # from 768 rows after fp8_dequant), and on exact q with the
                    # scale applied to the output; the dequant itself in torch.
                    deq = [((w.view(torch.uint8).to(torch.int16) - 128).to(torch.bfloat16)
                            * s.to(torch.bfloat16)[:, None]) for w, s in zip(ws[:1], s32[:1])]
                    qb = [(w.view(torch.uint8).to(torch.int16) - 128).to(torch.bfloat16) for w in ws[:1]]
                    variants["blas_qs"] = lambda: [torch.nn.functional.linear(x, d) for d in deq * len(ws)]
                    variants["blas_q_scale"] = lambda: [torch.nn.functional.linear(x, d).mul_(s16) for d, s16 in zip(qb * len(ws), sbf)]
                    variants["torch_dequant"] = lambda: [((w.view(torch.uint8).to(torch.int16) - 128).to(torch.bfloat16) * s16[:, None]) for w, s16 in zip(ws, sbf)]
                if cfgs and r % 128 == 0:
                    # w8a8_wmma_gemm_cfg: one fixed tile (bench entry; M % 128 == 0),
                    # on the padded copy where there is one.
                    src = pads or ws
                    for c in [int(v) for v in str(cfgs).split("+") if v]:
                        variants[f"cfg{c}"] = (lambda c=c: [ns.w8a8_wmma_gemm_cfg(w, x, s, c)
                                                             for w, s in zip(src, s32)])
                if only:
                    keep = set(str(only).split("+")) | {k2 for k2 in variants if k2.startswith("cfg")}
                    variants = {k2: v for k2, v in variants.items() if k2 in keep}
                ref = None
                for vname, fn in variants.items():
                    try:
                        us = _graph_us(torch, fn, len(ws))
                        out = fn()[0].float()
                        if ref is None:
                            wf = (ws[0].view(torch.uint8).to(torch.int32) - 128).float() * s32[0][:, None]
                            ref = x.float() @ wf.t()
                        err = (float((out - ref).norm() / ref.norm())
                               if out.shape == ref.shape else -1.0)
                        rec = {"shape": [n, kk], "layers": len(ws), "rows": r, "kernel": vname,
                               "us": round(us, 2), "gbs": round(n * kk / us / 1e3, 1),
                               "rel_fp32": round(err, 6)}
                        tot[(r, vname)] += us * len(ws)
                        if not pads:  # no copy needed: the _pad totals take the plain time
                            tot[(r, vname + "_pad")] += us * len(ws)
                        del out
                    except Exception as ex:
                        torch.cuda.synchronize()
                        rec = {"shape": [n, kk], "rows": r, "kernel": vname, "error": repr(ex)[:300]}
                    print("HOTW8KB " + json.dumps(rec), flush=True)
            del pads
        for (r, vname), us in sorted(tot.items()):
            print("HOTW8KB " + json.dumps({"total_dense_us_per_step": round(us, 1), "rows": r,
                                           "kernel": vname}), flush=True)

    if int(moe if moe is not None else 1):
        layers = []
        for mod in model.modules():
            w13 = getattr(mod, "w13_weight", None)
            w2 = getattr(mod, "w2_weight", None)
            if not isinstance(w13, torch.Tensor) or w13.dtype != torch.int8:
                continue
            e, n13, _ = w13.shape
            k2 = w2.size(1)
            layers.append((w13, mod.w13_weight_scale.reshape(e, n13), w2,
                           mod.w2_weight_scale.reshape(e, k2)))
        ops = [("builtin", ns.moe_w8a8_decode)]
        if lib:
            from _hip import load

            _, packet, _ = load(lib)
            ops.append((Path(lib).stem, packet))
        gen = torch.Generator(device="cpu").manual_seed(0)
        nl = len(layers)
        e, n13, k13 = layers[0][0].shape
        n2, k2 = layers[0][2].shape[1:]
        top_k = 8
        for t in row_list:
            if t > 16:
                continue
            ids = [torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(t)])
                   .to(torch.int32).cuda().contiguous() for _ in range(nl)]
            x = torch.randn(t, k13, device="cuda", dtype=torch.bfloat16)
            tw = torch.rand(t * top_k, device="cuda", dtype=torch.float32)
            slots = t * top_k
            touched = sum(int(i.unique().numel()) for i in ids) / nl
            b13 = touched * n13 * k13
            b2 = touched * n2 * k2
            outs = {}
            for name, op in ops:
                c2 = [torch.empty(slots, n13 // 2, device="cuda", dtype=torch.bfloat16) for _ in range(nl)]
                c3 = [torch.empty(slots, n2, device="cuda", dtype=torch.bfloat16) for _ in range(nl)]

                def w13_all(op=op, c2=c2):
                    for (w13, s13, _, _), i, c in zip(layers, ids, c2):
                        op(c, x, None, w13, s13, i, None, top_k, True)

                def w2_all(op=op, c2=c2, c3=c3):
                    for (_, _, w2, s2), i, a, c in zip(layers, ids, c2, c3):
                        op(c, a, None, w2, s2, i, tw, 1, False)

                try:
                    u13 = _graph_us(torch, w13_all, nl)
                    u2 = _graph_us(torch, w2_all, nl)
                    torch.cuda.synchronize()
                    outs[name] = (c2[0].float(), c3[0].float())
                    rec = {"moe_kernel": name, "tokens": t, "layers": nl, "experts_touched": touched,
                           "w13_us": round(u13, 2), "w13_gbs": round(b13 / u13 / 1e3, 1),
                           "w2_us": round(u2, 2), "w2_gbs": round(b2 / u2 / 1e3, 1),
                           "sum_us_per_step": round((u13 + u2) * nl, 1),
                           "w13_pitch": layers[0][0].stride(1), "w2_pitch": layers[0][2].stride(1)}
                    if name != "builtin":
                        r13, r2 = outs["builtin"]
                        rec["w13_maxdiff"] = float((outs[name][0] - r13).abs().max())
                        rec["w2_maxdiff"] = float((outs[name][1] - r2).abs().max())
                except Exception as ex:
                    torch.cuda.synchronize()
                    rec = {"moe_kernel": name, "tokens": t, "error": repr(ex)[:300]}
                print("HOTW8KB " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    orig = ns.w8a8_wmma_gemm

    def passthrough(w, x, s):
        return orig(w, x, s)

    ns.w8a8_wmma_gemm = counted(passthrough, name="strix.w8a8_wmma_gemm")

    def undo() -> None:
        ns.w8a8_wmma_gemm = orig

    return undo
