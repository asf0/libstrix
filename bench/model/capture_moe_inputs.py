# SPDX-License-Identifier: GPL-3.0-only
"""Record the routed-expert inputs of an int4 (WNA16) MoE model at prefill,
for calibrated quantization (quant_w4a16.py --calib).

    bench/container/run.sh python bench/model/capture_moe_inputs.py \
        --model /models/Qwen4-35B-A3B-W4A16-G128 --out /calib/run1 \
        --wikitext /wikitext/wikitext-2-raw/wiki.train.raw \
        --chat /calib/ultrachat/test_sft.parquet --chunks 12 --chunk-tokens 16384

Runs vLLM in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and wraps
strix::moe_wna16_run at the dispatcher: each prefill call (more than 64 tokens)
appends its hidden states (bf16 [T, H]) and routing (int16 [T, top_k]) to
`x_<layer>.bin` / `ids_<layer>.bin` under --out, layers numbered in the order
a forward reaches them. Decode steps replay CUDA graphs and are not recorded.
Prompts are --chunk-tokens windows, alternating between the wikitext text
(keep it off the split KLD is measured on: wiki.train.raw) and chat
conversations (a parquet file with a `messages` column, rendered with the
model's chat template), one window per prefill chunk. `meta.json` lists the
layer shapes and token counts.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent / "hot_candidates"))


def windows(tok, args) -> list[list[int]]:
    n = args.chunk_tokens
    out_w, out_c = [], []
    if args.wikitext:
        ids = tok.encode(Path(args.wikitext).read_text())
        out_w = [ids[i : i + n] for i in range(0, len(ids) - n + 1, n)]
    if args.chat:
        import pyarrow.parquet as pq

        docs = pq.read_table(args.chat, columns=["messages"]).to_pylist()
        random.Random(args.seed).shuffle(docs)
        buf: list[int] = []
        for d in docs:
            got = tok.apply_chat_template(d["messages"], tokenize=True)
            # transformers 5 returns a dict (return_dict defaults to True there)
            buf += list(got["input_ids"] if hasattr(got, "keys") else got)
            while len(buf) >= n:
                out_c.append(buf[:n])
                buf = buf[n:]
            if len(out_c) * 2 >= args.chunks + 1:
                break
    random.Random(args.seed).shuffle(out_w)
    seqs = []
    for i in range(args.chunks):
        src = (out_w, out_c) if i % 2 == 0 else (out_c, out_w)
        pick = src[0] if src[0] else src[1]
        if not pick:
            raise ValueError("not enough calibration text")
        seqs.append(pick.pop())
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tokenizer")
    ap.add_argument("--wikitext")
    ap.add_argument("--chat")
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--chunk-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    args = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from _override import Override

    llm = LLM(
        model=args.model,
        tokenizer=args.tokenizer or args.model,
        trust_remote_code=True,
        language_model_only=True,
        engram_config={"disk_offload": False, "cpu_offload": False},
        kv_cache_dtype="fp8",
        max_model_len=args.chunk_tokens + 16,
        max_num_batched_tokens=args.chunk_tokens,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
    )
    tok = llm.get_tokenizer()
    seqs = windows(tok, args)
    args.out.mkdir(parents=True, exist_ok=True)

    layers: dict[int, int] = {}  # w1 data_ptr -> layer
    shapes: dict[int, dict] = {}
    tokens: dict[int, int] = {}
    files: dict[int, tuple] = {}

    def record(orig, *a, **kw):
        x, w1, ids = a[2], a[3], a[11]
        if x.size(0) > 64:
            key = w1.data_ptr()
            if key not in layers:
                layers[key] = len(layers)
                shapes[layers[key]] = {"w1": list(w1.shape), "x": list(x.shape[1:]),
                                       "top_k": ids.size(1)}
            li = layers[key]
            if li not in files:
                files[li] = (open(args.out / f"x_{li}.bin", "wb"), open(args.out / f"ids_{li}.bin", "wb"))
            fx, fi = files[li]
            x.detach().contiguous().view(torch.int16).cpu().numpy().tofile(fx)
            ids.detach().to(torch.int16).contiguous().cpu().numpy().tofile(fi)
            tokens[li] = tokens.get(li, 0) + x.size(0)
        return orig(*a, **kw)

    ov = Override("strix", "CUDA")  # uncounted outside the hot-A/B engine
    ov.wrap("moe_wna16_run", record)
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    try:
        for i, ids in enumerate(seqs):
            llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
            print(f"chunk {i + 1}/{len(seqs)}: {len(ids)} tokens, {len(layers)} layers", flush=True)
    finally:
        ov.undo()
        for fx, fi in files.values():
            fx.close()
            fi.close()
    meta = {"model": args.model, "chunks": len(seqs), "chunk_tokens": args.chunk_tokens,
            "layers": {str(k): {**shapes[k], "tokens": tokens[k]} for k in sorted(shapes)}}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v["tokens"] for k, v in meta["layers"].items()}))


if __name__ == "__main__":
    main()
