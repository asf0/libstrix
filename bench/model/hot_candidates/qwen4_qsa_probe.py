# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B QSA prefill calls as the plugin sees them (the engine's
output is unchanged): rows, block-table shape, the requests in token_to_req,
the largest selected position and the cache dtype of every
qsa_sparse_paged_attention call, and rows / page-table shape of every
qsa_mqa_paged call, with at least `min_rows` rows (default 512), and
whether it ran in the speculator's draft prefill (`draft`). One
`HOTQSAP {json}` line per distinct record at undo.

    --arm p=bench/model/hot_candidates/qwen4_qsa_probe.py --workload prefill
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"min_rows": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(min_rows=None):
    import torch
    from hot_swap_ext import counted
    from vllm.models.qwen4_exp.amd.ops import qsa as ops

    lo = int(min_rows or 512)
    seen = Counter()
    orig_attn, orig_idx = ops.qsa_sparse_paged_attention, ops.qsa_mqa_paged
    in_draft = [0]
    try:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            TargetDependentARSpeculator as spec_cls,
        )
    except ImportError:
        spec_cls = None
    orig_prefill = vars(spec_cls).get("_prefill") if spec_cls is not None else None
    if orig_prefill is not None:
        def _prefill(self, *a, **kw):
            in_draft[0] += 1
            try:
                return orig_prefill(self, *a, **kw)
            finally:
                in_draft[0] -= 1

        spec_cls._prefill = _prefill

    def attn(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None,
             **kw):
        if q.shape[0] >= lo and not torch.cuda.is_current_stream_capturing():
            seen[json.dumps({
                "op": "attn", "draft": bool(in_draft[0]), "rows": int(q.shape[0]), "bt": list(block_table.shape),
                "reqs": int(token_to_req.unique().numel()),
                "max_sel": int(logical_indices.max()), "kv": str(k_cache.dtype),
                "k_shape": list(k_cache.shape), "sel": list(logical_indices.shape)})] += 1
        return orig_attn(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                         out, **kw)

    def idx(q, k_cache, page_table, token_to_req, *a, **kw):
        if q.shape[0] >= lo and not torch.cuda.is_current_stream_capturing():
            seen[json.dumps({"op": "idx", "draft": bool(in_draft[0]), "rows": int(q.shape[0]),
                             "pt": list(page_table.shape), "q": list(q.shape),
                             "kv": str(k_cache.dtype)})] += 1
        return orig_idx(q, k_cache, page_table, token_to_req, *a, **kw)

    ops.qsa_sparse_paged_attention = counted(attn, "qsa_sparse_paged_attention")
    ops.qsa_mqa_paged = counted(idx, "qsa_mqa_paged")

    def undo():
        ops.qsa_sparse_paged_attention, ops.qsa_mqa_paged = orig_attn, orig_idx
        if orig_prefill is not None:
            spec_cls._prefill = orig_prefill
        for k, n in sorted(seen.items()):
            print("HOTQSAP " + json.dumps({**json.loads(k), "calls": n}), flush=True)

    return undo
