# SPDX-License-Identifier: GPL-3.0-only
"""Reference outputs from a checkpoint's own Hugging Face modeling code.

For models no stock vLLM runs on ROCm (Raon-1-mini: its modeling_raon1_mini.py
is plain torch, MXFP8 experts dequantized per call off sm_100), this writes
the files the vLLM-side checks compare against:

    # greedy tokens, e2e_check.py's format and prompts
    python bench/model/hf_reference.py e2e --model /models/M --out /work/hf_e2e.json
    python bench/model/e2e_check.py --model /models/M --attention-backend '' \
        --out /work/vllm_e2e.json --compare /work/hf_e2e.json

    # top-K prompt logprobs at depth, kld_check.py's reference format
    python bench/model/hf_reference.py kld --model /models/M --depth 2048 \
        --out /work/hf_kld2k.json
    python bench/model/kld_check.py --model /models/M --attention-backend '' \
        --depth 2048 --out /work/vllm_kld2k.json --compare /work/hf_kld2k.json

Runs in the image like the other bench scripts (bench/container/run.sh). The
model loads with trust_remote_code in bf16 on the GPU; prompts are prefilled
in --chunk-token chunks through the model's own cache, so attention memory
stays bounded at depth. Logits are taken in fp32 (log_softmax), as vLLM's.
--reasoning-effort calls the model's set_reasoning_effort when it has one
(Raon: the default is the config's, "high", which is also vLLM's default).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_check import PROMPTS  # noqa: E402
from kld_check import build_sequences  # noqa: E402


def load(model_dir: str, effort: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    if effort is not None:
        if not hasattr(model, "set_reasoning_effort"):
            sys.exit("--reasoning-effort: the model has no set_reasoning_effort")
        model.set_reasoning_effort(None if effort == "default" else effort)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    return tok, model


@torch.inference_mode()
def prefill(model, ids: list[int], chunk: int, keep_from: int | None = None):
    """Runs `ids` through the model in chunks. Returns the cache and the fp32
    log-probs of the positions >= `keep_from` (predicting the next token),
    or of the last position only when `keep_from` is None."""
    cache = None
    kept = []
    for start in range(0, len(ids), chunk):
        part = torch.tensor([ids[start : start + chunk]], device="cuda")
        last = start + chunk >= len(ids)
        if keep_from is None:
            keep = 1 if last else 0
        else:
            keep = min(max(0, start + part.shape[1] - keep_from), part.shape[1])
        out = model(
            input_ids=part,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=max(keep, 1),
        )
        cache = out.past_key_values
        if keep:
            kept.append(torch.log_softmax(out.logits[0, -keep:].float(), -1))
    return cache, torch.cat(kept) if kept else None


@torch.inference_mode()
def greedy(model, ids: list[int], max_tokens: int, eos: set[int], chunk: int):
    cache, logprobs = prefill(model, ids, chunk)
    lp = logprobs[-1]
    out_ids, gaps = [], []
    for _ in range(max_tokens):
        top = torch.topk(lp, 2)
        nxt = int(top.indices[0])
        out_ids.append(nxt)
        gaps.append(float(top.values[0] - top.values[1]))
        if nxt in eos:
            break
        out = model(
            input_ids=torch.tensor([[nxt]], device="cuda"),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    return out_ids, gaps


def eos_ids(model, tok) -> set[int]:
    ids = getattr(model.generation_config, "eos_token_id", None)
    if ids is None:
        ids = tok.eos_token_id
    return set(ids if isinstance(ids, list) else [ids])


def run_e2e(args, tok, model) -> None:
    eos = eos_ids(model, tok)
    outputs = []
    for q in PROMPTS:
        # vLLM's LLM.chat: render the template, tokenize without special tokens.
        text = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, add_special_tokens=False).input_ids
        t0 = time.time()
        gen, gaps = greedy(model, ids, args.max_tokens, eos, args.chunk)
        print(f"{len(ids)} prompt + {len(gen)} tokens in {time.time() - t0:.0f} s", flush=True)
        outputs.append(
            {
                "ids": gen,
                "text": tok.decode(gen, skip_special_tokens=True),
                "gaps": gaps,
                "prompt": hashlib.md5(str(list(ids)).encode()).hexdigest(),
            }
        )
    settings = {
        "model": Path(args.model).name,
        # What the vLLM side must run with (e2e_check compares these).
        "kv_cache_dtype": args.kv_cache_dtype,
        "ctx": 0,
        "batch": False,
        "mtp": 0,
        "max_tokens": args.max_tokens,
        "mamba_ssm_cache_dtype": "auto",
        "strix_disable": "hf-reference",
    }
    Path(args.out).write_text(json.dumps({"settings": settings, "outputs": outputs}, indent=1))
    print("SAMPLE:", outputs[0]["text"][:300].replace("\n", " "))


def run_kld(args, tok, model) -> None:
    if not args.corpus:
        sys.exit("kld needs --corpus or $STRIX_WIKITEXT")
    seqs = build_sequences(tok, Path(args.corpus), args.depth, args.continuation, args.samples)
    rows = []
    for ids in seqs:
        t0 = time.time()
        # Position i's distribution (predicting ids[i]) comes from position i - 1.
        _, lp = prefill(model, ids[:-1], args.chunk, keep_from=args.depth - 1)
        top = torch.topk(lp, args.topk)
        rows.append(
            [
                {int(i): float(v) for i, v in zip(ix.tolist(), vs.tolist())}
                for ix, vs in zip(top.indices, top.values)
            ]
        )
        print(f"{len(ids)} tokens in {time.time() - t0:.0f} s", flush=True)
    data = {
        "seqs": seqs,
        "rows": rows,
        "depth": args.depth,
        "continuation": args.continuation,
        "topk": args.topk,
    }
    Path(args.out).write_text(json.dumps(data))
    print(f"wrote {sum(len(r) for r in rows)} positions to {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("e2e", "kld"))
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, default=1024, help="prefill chunk (tokens)")
    p.add_argument(
        "--reasoning-effort",
        help="set_reasoning_effort(...) when the model has it ('default': the config's)",
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--kv-cache-dtype",
        default="auto",
        help="e2e: the vLLM side's --kv-cache-dtype (recorded for e2e_check --compare)",
    )
    p.add_argument("--corpus", default=os.environ.get("STRIX_WIKITEXT"))
    p.add_argument("--depth", type=int, default=2048)
    p.add_argument("--continuation", type=int, default=512)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--topk", type=int, default=20)
    args = p.parse_args()
    tok, model = load(args.model, args.reasoning_effort)
    (run_e2e if args.mode == "e2e" else run_kld)(args, tok, model)


if __name__ == "__main__":
    main()
