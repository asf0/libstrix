# SPDX-License-Identifier: GPL-3.0-only
"""Compressed-tensors W8A8 int8 linears (strix_vllm.int8, StrixW8A8LinearKernel)
at decode sizes on the W8A16 kernels: bf16 activations against the stored
int8 per-channel weights, no activation quantization.

The baseline runs every row count through strix::w8a8_wmma_gemm (16-row
tiles, activations quantized per (row, 128-group) inside the op). This
candidate wraps `torch.ops.strix.w8a8_wmma_gemm`, which
vllm::strix_w8a8_apply (an opaque custom op) looks up at call time, and for
calls of <= `max_rows` rows on a known W8A8 weight runs instead:

- `mode=skinny` (default): strix::w8a16_skinny_gemm(w, x, s_bf16, None, cu, 0)
  for 1-8 rows (the kernel's limit).
- `mode=stream`: strix::w8a16_stream_gemm(x, w, s_bf16, None, 0, -1) (1-64).
- `mode=off`: unchanged (the arm for `check=` alone).
- `stream_max=S`: in skinny mode, rows max_rows+1..S on w8a16_stream_gemm.
- `pad_all=1` (with pad=1): the remaining (larger) calls run w8a8_wmma_gemm on
  the padded copy too, as strix_vllm.int8 with w8a8_decode lays the weights.

The weights are the layer's own uint8 (excess-128, flipped in place at load)
[N, K] rows, read in place. `pad=1` reads a copy with the row stride moved off
the 1 KiB multiple (K = 2048 / 4096 rows alias in the vector caches), as
strix_vllm.linear._pack_w8_rows lays out W8A16 weights; the copy is freed at
undo. Scales: the layer's fp32 [N] as bf16 (the checkpoint stores bf16, so
exact).

`check=N`: up to N eager calls of scheduled batches (not the model runner's
warmup _dummy_run) per (N, K) shape compare skinny and
w8a8_wmma_gemm with an fp32 product of the dequantized weight on at most 4 live
rows; one `HOTW8A8 {json}` line per shape at undo.

RECAPTURE_ONLY: the wrapped op runs inside vllm::strix_w8a8_apply.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"mode": None, "pad": None, "max_rows": None, "check": None,
          "stream_max": None, "pad_all": None}
RECAPTURE_ONLY = True


def _w8a8_layers():
    from _runner import model_runner

    out = []
    for name, mod in model_runner().get_model().named_modules():
        qm = getattr(mod, "quant_method", None)
        scheme = getattr(mod, "scheme", None)
        kernel = getattr(scheme, "kernel", None)
        if kernel is None or type(kernel).__name__ != "StrixW8A8LinearKernel":
            continue
        if not getattr(kernel, "_strix", False):
            continue
        out.append((name, mod))
    return out


def patch(mode=None, pad=None, max_rows=None, check=None, stream_max=None, pad_all=None):
    import torch
    from hot_swap_ext import counted
    from vllm.utils.platform_utils import num_compute_units

    mode = mode or "skinny"
    if mode not in ("skinny", "stream", "off"):
        raise ValueError(f"w8a8_skinny: mode must be skinny, stream or off, got {mode!r}")
    pad = bool(int(pad or 0))
    max_rows = int(max_rows or (8 if mode != "stream" else 64))
    n_check = int(check or 0)
    smax = int(stream_max or 0)
    pad_all = bool(int(pad_all or 0))
    cu = num_compute_units()

    layers = _w8a8_layers()
    if not layers:
        raise RuntimeError("w8a8_skinny: no StrixW8A8LinearKernel layers in the model")
    table = {}
    extra = 0
    for name, mod in layers:
        w = mod.weight
        s = mod.weight_scale.reshape(-1).to(torch.bfloat16).contiguous()
        n, k = w.shape
        wu = w
        if pad and k % 1024 == 0 and w.stride(0) == k:
            buf = torch.empty((n, k + 128), dtype=torch.uint8, device=w.device)
            wu = buf[:, :k]
            wu.copy_(w)
            extra += buf.numel()
        table[w.data_ptr()] = (wu, s, name)
    print(f"HOTW8A8 layers={len(table)} mode={mode} pad={pad} max_rows={max_rows} "
          f"pad_copy_gib={extra / 2**30:.3f}", flush=True)

    ns = torch.ops.strix
    orig = ns.w8a8_wmma_gemm
    skinny = ns.w8a16_skinny_gemm
    stream = getattr(ns, "w8a16_stream_gemm", None)
    stats = defaultdict(lambda: {"calls": 0, "sk": [], "wm": [], "rows": set()})

    def compare(w, x, s32, entry):
        n, k = w.shape
        st = stats[f"{n}x{k}"]
        if st["calls"] >= n_check:
            return
        st["calls"] += 1
        st["rows"].add(x.size(0))
        m = x.size(0)
        sel = list(range(m)) if m <= 4 else [i * (m - 1) // 3 for i in range(4)]
        xs = x[sel].contiguous()
        wf = (w.view(torch.uint8).to(torch.int32) - 128).float() * s32.reshape(-1, 1).float()
        ref = xs.float() @ wf.t()
        wu, sb, _ = entry
        sk = skinny(wu, xs, sb, None, cu, 0).float()
        wm = orig(w, xs, s32).float()
        den = ref.norm().clamp_min(1e-12)
        st["sk"].append(float((sk - ref).norm() / den))
        st["wm"].append(float((wm - ref).norm() / den))

    dummy = {"depth": 0}
    restore = []
    if n_check:
        # Warmup and capture-warmup runs (the model runner's _dummy_run) feed
        # dummy rows: only scheduled batches count.
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        orig_dummy = GPUModelRunner._dummy_run

        def _dummy_run(self, *a, **kw):
            dummy["depth"] += 1
            try:
                return orig_dummy(self, *a, **kw)
            finally:
                dummy["depth"] -= 1

        GPUModelRunner._dummy_run = _dummy_run
        restore.append(lambda: setattr(GPUModelRunner, "_dummy_run", orig_dummy))

    def gemm(w, x, s):
        entry = table.get(w.data_ptr())
        rows = x.size(0)
        if (entry is not None and n_check and not dummy["depth"]
                and not torch.cuda.is_current_stream_capturing()):
            try:
                compare(w, x, s, entry)
            except Exception as e:  # never fail the engine's step
                print(f"HOTW8A8 error {e!r}"[:400], flush=True)
        if entry is None or mode == "off":
            return orig(w, x, s)
        wu, sb, _ = entry
        if rows > max_rows:
            if rows <= smax:
                return stream(x, wu, sb, None, 0, -1)
            return orig(wu if pad_all else w, x, s)
        if mode == "skinny":
            return skinny(wu, x, sb, None, cu, 0)
        return stream(x, wu, sb, None, 0, -1)

    ns.w8a8_wmma_gemm = counted(gemm, name="strix.w8a8_wmma_gemm")

    def undo():
        ns.w8a8_wmma_gemm = orig
        for r in restore:
            r()
        table.clear()
        for k, st in sorted(stats.items()):
            if not st["sk"]:
                continue
            print("HOTW8A8 " + json.dumps({
                "shape": k, "calls": st["calls"], "rows": sorted(st["rows"])[:8],
                "skinny_rel_max": round(max(st["sk"]), 6),
                "skinny_rel_mean": round(sum(st["sk"]) / len(st["sk"]), 6),
                "w8a8_rel_max": round(max(st["wm"]), 6),
                "w8a8_rel_mean": round(sum(st["wm"]) / len(st["wm"]), 6)}), flush=True)

    return undo
