# SPDX-License-Identifier: GPL-3.0-only
"""dense_w8 on or off in one engine (strix_vllm.dense_w8), for a server
started with the copies made (STRIX_ENABLE=dense_w8, or a gated model).

The copies are made at load, so the baseline of such a server reads them;
this candidate decides per arm whether matmuls of <= 8 rows read them:

- `mode=bf16` (default): no batch reads the int8 copies (dense_w8.skinny_ok
  answers False), so every dense linear, the LM head and the qwen4_exp HC up
  mix take the bf16 path they take without dense_w8: vLLM's
  rocm_unquantized_gemm_impl inside the same custom op, or the plugin's
  unfused / fused HC mix.
- `mode=w8`: unchanged (the copies' own arm, for `check=` alone).

`skinny_ok` is looked up at call time inside opaque custom ops
(vllm::strix_dense_w8_apply, vllm::strix_hc_up_gate_mix), outside the
torch.compile trace: RECAPTURE_ONLY.

`check=N`: on eager calls (prefill, logits of the last prompt token) of
scheduled batches (not the model runner's warmup _dummy_run), up to N calls
per layer kind (layer index replaced by N) compare the int8 copy and
the bf16 GEMM with an fp32 product of the bf16 weight, on at most 4 live
rows of each call. At undo: one `HOTW8 {json}` line per kind (relative
Frobenius error of int8 and of bf16 against fp32, max and mean over calls),
one with the converted layers and their bytes, and one per bf16 linear the
copies skipped (fell back, or past STRIX_DENSE_W8_MAX_GB).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"mode": None, "check": None}
RECAPTURE_ONLY = True


def _layer_names():
    """weight data_ptr -> module name, and the bf16 2-D linears without a copy."""
    import torch
    from _runner import model_runner

    model = model_runner().get_model()
    names, skipped, conv = {}, [], {"layers": 0, "bytes": 0}
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16:
            continue
        qm = type(getattr(mod, "quant_method", None)).__name__
        if qm not in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod"):
            continue
        w8 = getattr(mod, "_strix_w8", None)
        if w8 is not None:
            names[w.data_ptr()] = name
            conv["layers"] += 1
            conv["bytes"] += w8[0].numel() + w8[1].numel() * w8[1].element_size()
        elif not name.endswith("embed_tokens"):
            skipped.append((name, list(w.shape)))
    return names, skipped, conv


def patch(mode=None, check=None):
    import torch
    from hot_swap_ext import counted
    from strix_vllm import dense_w8
    from vllm.model_executor.layers import utils as lu

    mode = mode or "bf16"
    if mode not in ("bf16", "w8"):
        raise ValueError(f"dense_w8_toggle: mode must be bf16 or w8, got {mode!r}")
    if not dense_w8._BY_WEIGHT:
        raise RuntimeError("dense_w8_toggle: the engine made no int8 copies (STRIX_ENABLE=dense_w8)")

    orig_ok = dense_w8.skinny_ok
    if mode == "bf16":
        def skinny_ok(rows, w_q):
            return False
    else:
        skinny_ok = orig_ok
    dense_w8.skinny_ok = counted(skinny_ok, name="dense_w8.skinny_ok")

    n_check = int(check or 0)
    restore = []
    stats = defaultdict(lambda: {"calls": 0, "w8": [], "bf16": [], "rows": set()})
    names, skipped, conv = ({}, [], {}) if not n_check else _layer_names()
    by_q = {v[0].data_ptr(): ptr for ptr, v in dense_w8._BY_WEIGHT.items()}
    weights = {}

    if n_check:
        from _runner import model_runner

        for mod in model_runner().get_model().modules():
            w = getattr(mod, "weight", None)
            if getattr(mod, "_strix_w8", None) is not None:
                weights[w.data_ptr()] = w

    # The built-in op, not this candidate's wrapper (which would recurse).
    skinny_op = torch.ops.strix.w8a16_skinny_gemm

    def kind(ptr):
        return re.sub(r"\.\d+\.", ".N.", names.get(ptr, f"?{ptr:x}"))

    dummy = {"depth": 0}

    def compare(x_2d, ptr, rows_total):
        # Warmup and capture-warmup runs (the model runner's _dummy_run) feed
        # dummy rows: only scheduled batches count.
        if dummy["depth"]:
            return
        w8 = dense_w8._BY_WEIGHT.get(ptr)
        w = weights.get(ptr)
        if w8 is None or w is None:
            return
        k = kind(ptr)
        st = stats[k]
        if st["calls"] >= n_check:
            return
        st["calls"] += 1
        st["rows"].add(rows_total)
        n = x_2d.size(0)
        sel = list(range(n)) if n <= 4 else [i * (n - 1) // 3 for i in range(4)]
        x = x_2d[sel].contiguous()
        w_q, w_s, group, cu = w8
        ref = x.float() @ w.float().t()
        q8 = skinny_op(w_q, x, w_s, None, cu, group).float()
        bf = (x @ w.t()).float()
        den = ref.norm().clamp_min(1e-12)
        st["w8"].append(float((q8 - ref).norm() / den))
        st["bf16"].append(float((bf - ref).norm() / den))

    def safe(fn, *a):
        try:
            fn(*a)
        except Exception as e:  # never fail the engine's step
            print(f"HOTW8 error {e!r}"[:400], flush=True)

    if n_check:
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

        orig_gemm = lu.rocm_unquantized_gemm_impl

        def gemm(x, weight, bias=None):
            if not torch.cuda.is_current_stream_capturing() and weight.data_ptr() in weights:
                safe(compare, x.reshape(-1, x.shape[-1]), weight.data_ptr(), x.numel() // x.shape[-1])
            return orig_gemm(x, weight, bias)

        lu.rocm_unquantized_gemm_impl = gemm
        restore.append(lambda: setattr(lu, "rocm_unquantized_gemm_impl", orig_gemm))

        ns = torch.ops.strix
        orig_skinny = ns.w8a16_skinny_gemm

        def skinny(w_q, x, w_s, bias, cu, group):
            if not torch.cuda.is_current_stream_capturing():
                ptr = by_q.get(w_q.data_ptr())
                if ptr is not None:
                    safe(compare, x, ptr, x.size(0))
            return orig_skinny(w_q, x, w_s, bias, cu, group)

        ns.w8a16_skinny_gemm = skinny
        restore.append(lambda: setattr(ns, "w8a16_skinny_gemm", orig_skinny))

        if hasattr(ns, "hc_up_gate_mix_bf16"):
            orig_hc = ns.hc_up_gate_mix_bf16

            def hc_mix(y, x, lowrank, weight):
                if not torch.cuda.is_current_stream_capturing() and weight.data_ptr() in weights:
                    safe(compare, lowrank, weight.data_ptr(), lowrank.size(0))
                return orig_hc(y, x, lowrank, weight)

            ns.hc_up_gate_mix_bf16 = hc_mix
            restore.append(lambda: setattr(ns, "hc_up_gate_mix_bf16", orig_hc))

    def undo() -> None:
        dense_w8.skinny_ok = orig_ok
        for r in reversed(restore):
            r()
        if not n_check:
            return
        print("HOTW8 " + json.dumps({"converted_layers": conv["layers"],
              "copy_gib": round(conv["bytes"] / 2**30, 3),
              "budget_gib": round(dense_w8._MAX_BYTES / 2**30, 1)}), flush=True)
        for name, shape in skipped:
            print("HOTW8 " + json.dumps({"skipped": name, "shape": shape}), flush=True)
        for k, st in sorted(stats.items()):
            if not st["w8"]:
                continue
            print("HOTW8 " + json.dumps({
                "kind": k, "calls": st["calls"], "rows": sorted(st["rows"])[:6],
                "w8_rel_max": round(max(st["w8"]), 5),
                "w8_rel_mean": round(sum(st["w8"]) / len(st["w8"]), 5),
                "bf16_rel_max": round(max(st["bf16"]), 5),
                "bf16_rel_mean": round(sum(st["bf16"]) / len(st["bf16"]), 5)}), flush=True)

    return undo
