# SPDX-License-Identifier: GPL-3.0-only
"""The LM head a DFlash 2 draft (Raon-1-mini-dflash2) proposes from.

The draft shares the target's head; on Raon-1-mini dense_w8 gives that head
an int8 copy, which the draft reads for its k rows each step (665 MB, ~2.8
ms). Modes replace the draft's `compute_candidates` (the head GEMM and the
selector's top-k) and leave the target's verify alone, so every arm's output
is still the target's greedy choice; only the drafts, and so the acceptance
and the token path near ties, change:

- `w8`: the current path, wrapped (control).
- `bf16`: the bf16 head (F.linear) and the same top-k.
- `w4`: this checkout's draft_head.install_w4_head: int4 logits
  (w4a16_skinny_gemm, group `group`), their top `k` recomputed from the bf16
  rows, top-k of those (the bf16 head's candidates whenever they are in the
  int4 top `k`). `rescore=false`: the int4 logits alone.

    --arm w4=bench/model/hot_candidates/raon_draft_head.py:mode=w4
    --sweep 'bench/model/hot_candidates/raon_draft_head.py:mode=w4,group=32|128,k=32|64'
    --arm bf16=bench/model/hot_candidates/raon_draft_head.py:mode=bf16

The head runs inside the draft's FULL graph, outside its compiled module:
a recapture is enough (hot_ab recaptures every arm).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _checkout import load_module
from _runner import draft_model

PARAMS = {"mode": "w4", "group": 128, "k": 64, "rescore": True}


def patch(mode="w4", group=128, k=64, rescore=True):
    import torch
    from hot_swap_ext import counted

    model = draft_model()
    if not hasattr(model, "compute_candidates"):
        raise RuntimeError("raon_draft_head: the draft has no compute_candidates (DFlash 2)")
    had_own = "compute_candidates" in vars(model)
    orig = model.compute_candidates
    undo_w4 = None
    if mode == "w8":
        model.compute_candidates = counted(orig, name="draft_head.w8")
    elif mode == "bf16":
        dh = load_module("python/strix_vllm/draft_head.py", "strix_hot_draft_head")
        head = model.lm_head
        lp = model.candidate_logits_processor
        top_k = int(model.model.candidate_selector.top_k)
        vocab = int(lp.org_vocab_size)
        w = head.weight

        def bf16_candidates(h):
            return dh.shortlist_topk(
                h, lambda x: torch.nn.functional.linear(x, w), w, vocab, top_k, top_k,
                lp.scale, lp.soft_cap, rescore=False,
            )

        model.compute_candidates = counted(bf16_candidates, name="draft_head.bf16")
    elif mode == "w4":
        dh = load_module("python/strix_vllm/draft_head.py", "strix_hot_draft_head")
        undo_w4 = dh.install_w4_head(model, model.lm_head, int(group), int(k), bool(rescore))
        if undo_w4 is None:
            raise RuntimeError("raon_draft_head: install_w4_head refused (see the log)")
        model.compute_candidates = counted(model.compute_candidates, name="draft_head.w4")
    else:
        raise ValueError(f"raon_draft_head: mode {mode!r} is not w8, bf16 or w4")

    def undo():
        if undo_w4 is not None:
            undo_w4()
        if had_own:
            model.compute_candidates = orig
        else:
            vars(model).pop("compute_candidates", None)
        torch.cuda.empty_cache()

    return undo
