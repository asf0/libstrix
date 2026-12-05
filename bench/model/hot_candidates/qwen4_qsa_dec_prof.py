# SPDX-License-Identifier: GPL-3.0-only
"""Where QSA decode time goes (Qwen4-35B-A3B / Flash-Next), per batch size; the
engine's output is unchanged.

During graph capture the arguments of the indexer's selection
(`qsa_select_paged_tokens`) and of the sparse attention
(`qsa_sparse_paged_attention`) are kept per row count (their static buffers
hold the last replayed decode step afterwards). At undo each row count's
pieces are timed under a CUDA graph of `reps` back-to-back calls (median of 5
replays, us per call): the whole selection, its scores (`qsa_mqa_paged`), the
top-k (`top_k_per_row_decode`), the index expansion, and the attention. One
`HOTQSAD {json}` line per row count. Run with --workload decode and the
batches to look at; the timed calls reuse inputs that stay in cache, so the
memory-bound parts read low.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"reps": None}
RECAPTURE_ONLY = True


def _us(torch, fn, reps):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(reps):
            fn()
    times = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0 / reps)
    del g
    return round(sorted(times)[2], 2)


def patch(reps=None):
    import torch
    from hot_swap_ext import counted
    from vllm.models.qwen4_exp.amd.ops import qsa

    reps = int(reps or 20)
    sel_orig = qsa.qsa_select_paged_tokens
    att_orig = qsa.qsa_sparse_paged_attention
    sel_args, att_args = {}, {}

    def select(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths,
               token_topk, compress_ratio, out=None, single_row_decode=False,
               max_seq_len=None):
        if torch.cuda.is_current_stream_capturing() and out is not None:
            sel_args[q.shape[0]] = (q, k_cache, page_table, token_to_req, query_positions,
                                    sequence_lengths, token_topk, compress_ratio, out,
                                    single_row_decode, max_seq_len)
        return sel_orig(q, k_cache, page_table, token_to_req, query_positions,
                        sequence_lengths, token_topk, compress_ratio, out,
                        single_row_decode, max_seq_len)

    def attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                  out=None, **kw):
        if torch.cuda.is_current_stream_capturing() and out is not None:
            att_args[q.shape[0]] = (q, k_cache, v_cache, logical_indices, block_table,
                                    token_to_req, out, kw)
        return att_orig(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                        out, **kw)

    qsa.qsa_select_paged_tokens = counted(select, "qsa_select_paged_tokens")
    qsa.qsa_sparse_paged_attention = counted(attention, "qsa_sparse_paged_attention")

    def undo() -> None:
        qsa.qsa_select_paged_tokens = sel_orig
        qsa.qsa_sparse_paged_attention = att_orig
        from vllm import _custom_ops as ops

        for rows in sorted(set(sel_args) | set(att_args)):
            rec = {"rows": rows}
            try:
                if rows in sel_args:
                    (q, kc, pt, t2r, qpos, slen, topk, ratio, out, single,
                     max_len) = sel_args[rows]
                    rec["single_row_decode"] = bool(single)
                    rec["max_seq_len"] = max_len
                    rec["select"] = _us(torch, lambda: sel_orig(
                        q, kc, pt, t2r, qpos, slen, topk, ratio, out, single, max_len), reps)
                    columns = pt.shape[1] * kc.shape[1]
                    if max_len is not None:
                        columns = min(columns, -(-max_len // ratio))
                    rec["columns"] = columns
                    block_topk = topk // ratio
                    holder = {}

                    def mqa():
                        holder["r"] = qsa.qsa_mqa_paged(q, kc, pt, t2r, qpos, slen, ratio,
                                                        num_columns=columns,
                                                        single_row_decode=single)

                    rec["mqa"] = _us(torch, mqa, reps)
                    logits, visible = holder["r"]
                    blocks = torch.empty((rows, block_topk), dtype=torch.int32, device=q.device)
                    rec["topk"] = _us(torch, lambda: ops.top_k_per_row_decode(
                        logits, 1, visible, blocks, rows, logits.stride(0), logits.stride(1),
                        block_topk), reps)
                    rec["expand"] = _us(torch, lambda: qsa.expand_qsa_block_indices_cuda(
                        blocks, qpos, slen, t2r, ratio, topk, out), reps)
                if rows in att_args:
                    q, kc, vc, idx, bt, t2r, out, kw = att_args[rows]
                    rec["attention"] = _us(torch, lambda: att_orig(
                        q, kc, vc, idx, bt, t2r, out, **kw), reps)
            except Exception as e:
                torch.cuda.synchronize()
                rec["error"] = repr(e)[:300]
            print("HOTQSAD " + json.dumps(rec), flush=True)
        sel_args.clear()
        att_args.clear()

    return undo
