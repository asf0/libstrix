# SPDX-License-Identifier: GPL-3.0-only
"""QSA sparse attention at prefill on real Qwen4-35B-A3B selections (16 query
heads, 2 KV heads, head_dim 256): vLLM's Triton kernel, strix
qsa_rows_attn_bf16 and qsa_union_attn_bf16 (bf16 cache, and its compact fp16
copy), against the WMMA compute floor of the work each kernel does.

The selections are the dumps of bench/model/hot_candidates/qwen4_qsa_union.py
({"idx", "token_to_req", "block_table"}); each request is timed on its own
rows (the union kernel takes one request). K / V / Q are random: the timing
depends on the selection, not the values.

    bench/container/run.sh python bench/kernels/qsa_prefill_q4.py /work/profiles/qsa_idx/qsa_idx_r8192_0.pt
"""

import argparse

import strix  # noqa: F401
import torch

TF = 40e12  # dense WMMA bf16 rate the prefill GEMMs reach on gfx1151


def main() -> None:
    from vllm.models.qwen4_exp.amd.ops import qsa as ops

    p = argparse.ArgumentParser()
    p.add_argument("dumps", nargs="+")
    p.add_argument("--page", type=int, default=512)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--no-triton", action="store_true")
    a = p.parse_args()
    torch.manual_seed(0)
    dev = "cuda"

    def timed(fn) -> float:
        fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(a.reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / a.reps

    for path in a.dumps:
        d = torch.load(path)
        idx_all, t2r_all = d["idx"].to(dev), d["token_to_req"].to(dev)
        for req in t2r_all.unique().tolist():
            sel = (t2r_all == req).nonzero().flatten()
            idx = idx_all[sel].contiguous()
            rows = idx.shape[0]
            ctx = int(idx.max()) + 1
            pages = (ctx + a.page - 1) // a.page
            kc = torch.randn(pages + 4, a.page, 2, 256, device=dev, dtype=torch.bfloat16)
            vc = torch.randn_like(kc)
            bt = torch.randperm(pages + 4, device=dev)[:pages].int().contiguous()
            q = torch.randn(rows, 16, 256, device=dev, dtype=torch.bfloat16)
            t2r = torch.zeros(rows, device=dev, dtype=torch.int32)
            valid = int((idx >= 0).sum())
            need = valid * 16 * 256 * 4  # QK + PV flops of the selected scores
            print(f"== {path} req {req}: rows {rows} ctx {ctx} selected/row "
                  f"{valid / rows:.0f}; compute floor {need / TF * 1e3:.2f} ms")
            ref = None
            if not a.no_triton:
                ref = ops.qsa_sparse_paged_attention(q, kc, vc, idx, bt[None], t2r)
                t = timed(lambda: ops.qsa_sparse_paged_attention(q, kc, vc, idx, bt[None], t2r))
                print(f"  triton  {t:7.2f} ms")
            out = torch.empty_like(q)
            arms = {
                "rows": lambda: torch.ops.strix.qsa_rows_attn_bf16(out, q, kc, vc, idx, bt[None], None),
                "union": lambda: torch.ops.strix.qsa_union_attn_bf16(out, q, kc, vc, idx, bt, 0, None, None),
                "union16": lambda: torch.ops.strix.qsa_union_attn_bf16(out, q, kc, vc, idx, bt, ctx, None, None),
            }
            for name, fn in arms.items():
                try:
                    t = timed(fn)
                except RuntimeError as e:
                    print(f"  {name:7s} error {str(e)[:120]}")
                    continue
                err = ""
                if ref is not None:
                    err = f" max|d| {(out.float() - ref.float()).abs().max().item():.3g}"
                print(f"  {name:7s} {t:7.2f} ms  {need / TF * 1e3 / t:.2f} of floor{err}")


if __name__ == "__main__":
    main()
