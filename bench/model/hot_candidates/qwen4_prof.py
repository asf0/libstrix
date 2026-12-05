# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B prefill: GPU time per layer type, from CUDA events around the
Python bodies the model's opaque custom ops call back into. The output is the
engine's (or qwen4_qsa's, given rows= / union= / decode=).

Timed (each a class method, so patching it reaches the live layers):

- `qsa`: Qwen4ExpQSAAttention._run_qsa (one QSA layer: indexer and attention)
- `qsa_indexer`: QSAIndexer.forward (projections, scores, top-k selection)
- `qsa_attn`: Qwen4ExpQSAImpl.forward (sparse attention over the selection)
- `gdn`: QwenGatedDeltaNetAttention._forward_core* (conv, chunked delta rule,
  gated norm; the in / out projections run in the compiled graph)
- `moe`: MoERunner._forward_impl (router top-k, experts, shared expert)
- `ple_lookup`: the PLE n-gram embedding lookup; `ple_conv`: its short conv
- `draft_prefill`: the speculator's draft prefill pass (`_prefill`, the MTP
  head over every prompt token of the chunk), as a whole; parts timed inside
  it are reported as `draft_<part>` (the MTP layer's QSA, MoE and so on)

The HC ops, the projections around GDN and QSA, norms, embedding and lm_head
run inside Inductor's graph and are not timed: they are the remainder of the
step. Only calls with at least `min_tokens` rows (default 512) and outside graph
capture count. At undo, one `HOTPROF {json}` line per (part, rows): calls,
distinct layers, total ms, ms per forward.

    --arm prof=bench/model/hot_candidates/qwen4_prof.py --workload prefill
    --arm prof8=bench/model/hot_candidates/qwen4_prof.py:rows=<lib>,union=<lib>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"rows": None, "union": None, "decode": None, "min_tokens": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def _rows(args, kwargs):
    import torch

    for a in (*args, *kwargs.values()):
        if isinstance(a, torch.Tensor) and a.dim() >= 1:
            return int(a.shape[0])
    return 0


def patch(rows=None, union=None, decode=None, min_tokens=None):
    import torch
    from hot_swap_ext import counted
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.models.qwen4_exp.amd import ple_layer
    from vllm.models.qwen4_exp.common import ngram_embedding
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention, Qwen4ExpQSAImpl
    from vllm.models.qwen4_exp.amd.qsa_indexer import QSAIndexer

    undo_qsa = None
    if rows or union or decode:
        import qwen4_qsa

        undo_qsa = qwen4_qsa.patch(decode=decode, rows=rows, union=union)
    floor = int(min_tokens or 512)
    events = []  # (part, rows, layer id, start, end)
    in_draft = [0]  # open draft prefill passes
    targets = [
        ("qsa", Qwen4ExpQSAAttention, "_run_qsa"),
        ("qsa_indexer", QSAIndexer, "forward"),
        ("qsa_attn", Qwen4ExpQSAImpl, "forward"),
        ("gdn", QwenGatedDeltaNetAttention, "_forward_core_rocm"),
        ("gdn", QwenGatedDeltaNetAttention, "_forward_core"),
        ("gdn", QwenGatedDeltaNetAttention, "_forward_core_fused_norm_packed"),
        ("moe", MoERunner, "_forward_impl"),
        ("ple_conv", ple_layer.Qwen4ExpPLELayer, "_short_conv"),
    ]
    for name in ("Qwen4ExpPLEDeviceEmbedding", "Qwen4ExpPLEPinnedHostEmbedding",
                 "Qwen4ExpPLEDiskEmbedding"):
        cls = getattr(ngram_embedding, name, None)
        if cls is not None:
            targets.append(("ple_lookup", cls, "forward"))
            if hasattr(cls, "sync_lookup"):
                targets.append(("ple_lookup", cls, "sync_lookup"))
    saved = []
    depth = defaultdict(int)  # part -> open timed calls (GDN cores nest)

    for part, cls, meth in targets:
        if not hasattr(cls, meth) or any(c is cls and m == meth for c, m, _ in saved):
            continue
        orig = getattr(cls, meth)

        def timed(self, *args, _orig=orig, _part=part, **kwargs):
            n = _rows(args, kwargs)
            if in_draft[0]:
                _part = "draft_" + _part
            if depth[_part] or n < floor or torch.cuda.is_current_stream_capturing():
                return _orig(self, *args, **kwargs)
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            depth[_part] += 1
            try:
                a.record()
                res = _orig(self, *args, **kwargs)
                b.record()
            finally:
                depth[_part] -= 1
            if len(events) < 500_000:
                events.append((_part, n, id(self), a, b))
            return res

        saved.append((cls, meth, vars(cls).get(meth)))
        setattr(cls, meth, counted(timed, name=f"{cls.__name__}.{meth}"))

    try:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            TargetDependentARSpeculator as spec_cls,
        )
    except ImportError:
        spec_cls = None
    if spec_cls is not None:
        orig_prefill = spec_cls._prefill

        def _prefill(self, num_reqs, num_tokens, *args, **kwargs):
            if num_tokens < floor or torch.cuda.is_current_stream_capturing():
                return orig_prefill(self, num_reqs, num_tokens, *args, **kwargs)
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            in_draft[0] += 1
            try:
                a.record()
                res = orig_prefill(self, num_reqs, num_tokens, *args, **kwargs)
                b.record()
            finally:
                in_draft[0] -= 1
            events.append(("draft_prefill", int(num_tokens), id(self), a, b))
            return res

        saved.append((spec_cls, "_prefill", vars(spec_cls).get("_prefill")))
        spec_cls._prefill = _prefill

    def undo() -> None:
        for cls, meth, orig in saved:
            if orig is None:
                delattr(cls, meth)  # it was inherited
            else:
                setattr(cls, meth, orig)
        if undo_qsa is not None:
            undo_qsa()
        torch.cuda.synchronize()
        acc = defaultdict(lambda: [0, set(), 0.0])
        for part, n, layer, a, b in events:
            r = acc[(part, n)]
            r[0] += 1
            r[1].add(layer)
            r[2] += a.elapsed_time(b)
        for (part, n), (calls, layers, ms) in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            fwd = calls / max(1, len(layers))
            print("HOTPROF " + json.dumps({
                "part": part, "rows": n, "calls": calls, "layers": len(layers),
                "forwards": round(fwd, 2), "ms": round(ms, 3),
                "ms_per_forward": round(ms / fwd, 3)}), flush=True)
        events.clear()

    return undo
