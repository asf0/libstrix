# SPDX-License-Identifier: GPL-3.0-only
"""GSM8K against a served recipe, with a paired comparison.

Greedy, thinking off, the same instruction as bench/model/gsm8k_check.py.
--out saves per-question correctness; --compare scores two saved runs on the
same questions with an exact McNemar test, which looks only at the questions
the two sides disagree on and is far more sensitive than comparing totals.

    python bench/container/gsm8k.py qwen3.6-35b-a3b-fp8-dflash2.yaml:STRIX_DISABLE=all --out stock.json
    python bench/container/gsm8k.py qwen3.6-35b-a3b-fp8-dflash2.yaml --out strix.json
    python bench/container/gsm8k.py --compare stock.json strix.json

Long prompts (--shots, --min-prompt-tokens): worked examples from the GSM8K
training split go in front of every question, so each prompt is prefilled in
one long step, which is what reaches the NPU prefill path (a step of at least
STRIX_NPU_MIN_TOKENS, 4,096, tokens without draft rows): the plain prompts
are far shorter and never take it. Run one request at a time with prefix
caching off, or the shared prefix comes from the cache and only the question
is prefilled:

    python bench/container/gsm8k.py "qwen3.8-27b.yaml:GPU_UTIL=0.82" \
        --shots 32 --min-prompt-tokens 4096 --no-prefix-cache --concurrency 1 --out npu.json

--shots N takes the first N training examples (their calculator annotations
<<...>> removed, the final "#### x" written as "Answer: x"); with
--min-prompt-tokens T more are added until the instruction and examples alone
are T tokens (the server's /tokenize, chat template applied, thinking off).
The saved JSON keeps each question's prompt and cached token counts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor

INSTRUCTION = "Solve the problem. End with a line 'Answer: <number>'.\n\n"
# vLLM's flags as common.yaml passes them (EXTRA_ARGS), for --no-prefix-cache.
DEFAULT_EXTRA_ARGS = "--enable-per-request-metrics --enable-prompt-tokens-details"


def worked_example(d: dict) -> str:
    """A training example as "Question: ...", its solution and "Answer: x"."""
    body, _, final = d["answer"].rpartition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"Question: {d['question'].strip()}\n{body}\nAnswer: {final.strip()}\n\n"


def build_prefix(train, shots: int, min_tokens: int, count) -> tuple[str, int, int]:
    """INSTRUCTION and the first `shots` worked examples, more while the
    prefix is under `min_tokens` tokens (count(text) -> tokens). Returns the
    prefix, the examples used and its token count (0 when not counted)."""
    prefix = INSTRUCTION + "".join(worked_example(train[i]) for i in range(shots))
    used, tokens = shots, (count(prefix + "Question: ") if min_tokens else 0)
    while min_tokens and tokens < min_tokens:
        if used >= len(train):
            raise SystemExit(f"the training split gives only {tokens} tokens of prefix")
        prefix += worked_example(train[used])
        used += 1
        tokens = count(prefix + "Question: ")
    return prefix, used, tokens


def last_number(text: str) -> str | None:
    m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text)
    nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Questions only a got right, only b got right, two-sided exact p."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="recipe.yaml[:ENV=VAL,...]")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out")
    ap.add_argument("--server-log", help="write the server's log here before it stops")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--shots", type=int, default=0,
                    help="worked examples from the training split before each question (long prompts)")
    ap.add_argument("--min-prompt-tokens", type=int, default=0,
                    help="add examples until the prefix alone is this many tokens")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="serve with --no-enable-prefix-caching (appended to EXTRA_ARGS)")
    args = ap.parse_args()

    if args.compare:
        a, b = (json.load(open(p))["hits"] for p in args.compare)
        assert len(a) == len(b), "runs cover different questions"
        only_a, only_b, p = mcnemar(a, b)
        print(f"A {sum(a)}/{len(a)}, B {sum(b)}/{len(b)}; only A right {only_a}, "
              f"only B right {only_b}; McNemar p = {p:.3f}")
        return

    from common import Server, parse_target
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n))
    recipe, env = parse_target(args.target)
    if args.no_prefix_cache:
        extra = env.get("EXTRA_ARGS", os.environ.get("EXTRA_ARGS", DEFAULT_EXTRA_ARGS))
        if "--no-enable-prefix-caching" not in extra.split():
            env["EXTRA_ARGS"] = f"{extra} --no-enable-prefix-caching".strip()
    long_prompts = args.shots > 0 or args.min_prompt_tokens > 0
    with Server(recipe, env) as s:
        prefix, shots, prefix_tokens = INSTRUCTION, 0, 0
        if long_prompts:
            train = load_dataset("openai/gsm8k", "main", split="train")

            def count(text: str) -> int:
                return s.post("/tokenize", {
                    "model": s.model, "messages": [{"role": "user", "content": text}],
                    "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
                })["count"]

            prefix, shots, prefix_tokens = build_prefix(train, args.shots, args.min_prompt_tokens, count)
            print(f"prefix: {shots} worked examples"
                  + (f", {prefix_tokens} tokens" if prefix_tokens else ""), flush=True)
            prefix += "Question: "

        def one(d) -> tuple[bool, int | None, int | None]:
            r = s.chat(prefix + d["question"], max_tokens=args.max_tokens)
            text = (r["choices"][0]["message"]["content"] or "") if "choices" in r else ""
            gold = d["answer"].split("####")[-1].strip().replace(",", "")
            pred = last_number(text)
            usage = r.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            return pred is not None and float(pred) == float(gold), usage.get("prompt_tokens"), cached

        with ThreadPoolExecutor(args.concurrency) as ex:
            rows = list(ex.map(one, data))
        if args.server_log:
            with open(args.server_log, "w") as f:
                f.write(s.logs())
    hits = [h for h, _, _ in rows]
    prompt_tokens = [p for _, p, _ in rows]
    cached = [c for _, _, c in rows]
    print(f"GSM8K {args.target}: {sum(hits)}/{args.n} = {sum(hits) / args.n:.3f}")
    known = [p for p in prompt_tokens if p is not None]
    if long_prompts and known:
        print(f"prompt tokens {min(known)}-{max(known)}; cached tokens "
              f"{sum(c or 0 for c in cached)} in all (0: every prompt was prefilled in full)")
    if args.out:
        out = {"target": args.target, "hits": hits}
        if long_prompts:
            out.update(shots=shots, prefix_tokens=prefix_tokens, prompt_tokens=prompt_tokens,
                       cached_tokens=cached, no_prefix_cache=args.no_prefix_cache)
        json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
