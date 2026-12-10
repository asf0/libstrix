# SPDX-License-Identifier: GPL-3.0-only
"""Speculative decoding speed, served: time per drafted step and acceptance.

For each target, 16 fixed chat prompts (greedy, thinking off, --max-tokens
each) are sent one at a time and then with each --concurrency level in flight
(a pool of N workers over the same prompts). Per level it reports:

- output tok/s (completion tokens over the wall time of the pass);
- ms per drafted step: the sum of the requests' decode time (first to last
  output token, vLLM's per-request metrics) over the sum of their verify
  steps. At N in flight this is the step time each request sees;
- tokens per step (1 + accepted drafts per verify step) and, from /metrics,
  the acceptance rate at each draft position (accepted at position i over
  verify steps);
- engine steps (vLLM's iteration-tokens histogram count) and the mean tokens
  scheduled per step.

A target without a draft reports ms per output token as its step time. Single
generations of drafted decode swing by 20 % and more (greedy outputs drift at
near-ties and acceptance follows the text), so compare ms per drafted step
over all 16 prompts, back to back on one image.

    python bench/container/spec_speed.py qwen4-35b-a3b-fp8.yaml:MTP=0 \\
        qwen4-35b-a3b-fp8.yaml qwen4-35b-a3b-fp8.yaml:MTP=3 --concurrency 4,8 \\
        --out /tmp/qwen4_spec.json

`--repeat 2` sends every prompt twice per level; `--recipe-sampling` sends no
sampling fields, so the requests sample with the recipe's defaults (what a
chat client gets; acceptance is lower than greedy).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import Server, parse_target, recipe_command, recipe_env
from spec_equiv import PROMPTS as EQUIV_PROMPTS

PROMPTS = EQUIV_PROMPTS + [
    "Write a C function that reverses a singly linked list in place, then explain its "
    "time and space complexity.",
    "Translate into French and then into German: 'The meeting has been moved to Thursday "
    "afternoon because the conference room is being renovated.' Explain any word choices.",
    "Give a JSON object describing three fictional employees with fields name, age, "
    "department, skills (a list) and start_date (ISO format). Output only the JSON.",
    "Explain the difference between TCP and UDP, with two examples of applications that "
    "use each and why.",
    "A rectangle has a perimeter of 46 cm and its length is 5 cm more than its width. "
    "Find its area. Solve step by step.",
    "Write a SQL query that returns the top 5 customers by total order value in 2024 from "
    "tables customers(id, name) and orders(id, customer_id, total, created_at). Explain it.",
    "Write a short story of about 150 words about a lighthouse keeper who finds a message "
    "in a bottle.",
    "Refactor this Python into idiomatic code and explain the changes:\n\n"
    "def f(l):\n    r = []\n    for i in range(len(l)):\n        if l[i] % 2 == 0:\n"
    "            r.append(l[i] * l[i])\n    return r\n",
]


def scrape(s: Server) -> dict[str, float]:
    """The /metrics lines this tool reads: counters summed over label sets,
    per-position acceptance by position."""
    with urllib.request.urlopen(s.base + "/metrics", timeout=30) as r:
        text = r.read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:]+)(\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        if name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            pos = re.search(r'position="(\d+)"', labels)
            name = f"accepted_pos{pos.group(1)}" if pos else name
        out[name] = out.get(name, 0.0) + val
    return out


def find_metrics(resp: dict) -> dict:
    """The per-request metrics object of a chat response (vLLM puts it at the
    top level as `metrics`; older builds nest it under the choice)."""
    if isinstance(resp.get("metrics"), dict):
        return resp["metrics"]
    for c in resp.get("choices", []):
        if isinstance(c.get("metrics"), dict):
            return c["metrics"]
    return {}


def one_pass(s: Server, prompts: list[str], n: int, max_tokens: int,
             recipe_sampling: bool, thinking: bool = False) -> dict:
    m0 = scrape(s)

    def gen(p: str) -> dict:
        r = s.chat(p, max_tokens=max_tokens, thinking=thinking,
                   recipe_sampling=recipe_sampling)
        if "error" in r:
            raise RuntimeError(r["error"])
        met = find_metrics(r)
        sd = met.get("speculative_decoding") or {}
        toks = r["usage"]["completion_tokens"]
        return {"tokens": toks, "gen_ms": met.get("generation_time_ms"),
                "ttft_ms": met.get("time_to_first_token_ms"),
                "steps": sd.get("num_spec_steps"),
                "accepted": sd.get("num_accepted_draft_tokens")}

    t0 = time.time()
    with ThreadPoolExecutor(n) as ex:
        reqs = list(ex.map(gen, prompts))
    wall = time.time() - t0
    m1 = scrape(s)

    def d(name: str) -> float:
        return m1.get(name, 0.0) - m0.get(name, 0.0)

    toks = sum(r["tokens"] for r in reqs)
    gen_ms = sum(r["gen_ms"] or 0.0 for r in reqs)
    drafted = all(r["steps"] for r in reqs)
    if drafted:
        steps = sum(r["steps"] for r in reqs)
        # generation_time spans first to last output token: the first token
        # comes from prefill, so the decode steps produced tokens - 1.
        ms_step = gen_ms / steps
    else:
        steps = sum(max(1, r["tokens"] - 1) for r in reqs)
        ms_step = gen_ms / steps
    res = {"n": n, "requests": len(reqs), "tokens": toks, "wall_s": round(wall, 2),
           "tok_s": round(toks / wall, 1), "ms_per_step": round(ms_step, 3),
           "ms_per_token": round(gen_ms / sum(max(1, r["tokens"] - 1) for r in reqs), 3),
           "ttft_ms_median": round(statistics.median(r["ttft_ms"] or 0 for r in reqs), 1)}
    nd = d("vllm:spec_decode_num_drafts_total")
    if nd:
        acc = d("vllm:spec_decode_num_accepted_tokens_total")
        res["tokens_per_step"] = round(1 + acc / nd, 3)
        pos = sorted(k for k in m1 if k.startswith("accepted_pos"))
        res["accept_by_pos"] = [round(d(k) / nd, 3) for k in pos]
        # per-request steps: spread of ms per drafted step across prompts
        per = [r["gen_ms"] / r["steps"] for r in reqs if r["steps"]]
        res["ms_per_step_p10_p90"] = [round(sorted(per)[len(per) // 10], 2),
                                      round(sorted(per)[(9 * len(per)) // 10], 2)]
    it = d("vllm:iteration_tokens_total_count")
    if it:
        res["engine_steps"] = int(it)
        res["tokens_per_engine_step"] = round(d("vllm:iteration_tokens_total_sum") / it, 2)
    return res


def run(target: str, levels: list[int], max_tokens: int, repeat: int,
        recipe_sampling: bool, log_dir: str | None = None,
        thinking: bool = False) -> dict:
    recipe, env = parse_target(target)
    extra = env.get("EXTRA_ARGS", "--enable-per-request-metrics --enable-prompt-tokens-details")
    mtp = env.get("MTP", recipe_env(recipe).get("MTP", "0"))
    # A layered target (`recipe.yaml+nospec/recipe.yaml`) runs the last
    # command any of its files sets.
    cmd = recipe_command(recipe)
    for part in recipe.split("+")[1:]:
        import yaml
        from common import RECIPES
        svc = next(iter(yaml.safe_load(open(RECIPES / part))["services"].values()))
        cmd = [str(c) for c in svc.get("command", cmd)]
    speculates = (mtp not in ("", "0")
                  or any(c.startswith("--speculative-config") for c in cmd))
    # vLLM refuses the per-request spec metrics flag on a run without a draft.
    if speculates and "--per-request-spec-decode-metrics" not in extra:
        extra += " --per-request-spec-decode-metrics summary"
    env["EXTRA_ARGS"] = extra
    prompts = PROMPTS * repeat
    with Server(recipe, env) as s:
        # Warm-up: first requests compile Triton kernels and fill caches.
        for p in PROMPTS[:2]:
            s.chat(p, max_tokens=32)
        passes = [one_pass(s, prompts, n, max_tokens, recipe_sampling, thinking) for n in [1, *levels]]
        kv = s.startup_numbers()
        if log_dir:
            import os
            os.makedirs(log_dir, exist_ok=True)
            name = re.sub(r"[^\w.=-]+", "_", target)[-150:]
            open(os.path.join(log_dir, name + ".log"), "w").write(s.logs())
    return {"target": target, "passes": passes, "kv_tokens": kv["kv_tokens"],
            "kv_gib": kv["kv_gib"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--concurrency", default="8",
                    help="requests in flight for the concurrent passes (comma list)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--recipe-sampling", action="store_true")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--logs", help="directory for each target's server log")
    args = ap.parse_args()
    levels = [int(x) for x in args.concurrency.split(",") if x]
    results = []
    for t in args.targets:
        try:
            r = run(t, levels, args.max_tokens, args.repeat, args.recipe_sampling, args.logs,
                    args.thinking)
        except Exception as e:  # noqa: BLE001  one failed target must not stop the rest
            print(json.dumps({"target": t, "error": str(e)[-2000:]}), flush=True)
            results.append({"target": t, "error": str(e)[-2000:]})
            continue
        results.append(r)
        for p in r["passes"]:
            print(json.dumps({"target": t, **p}), flush=True)
        if args.out:
            json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
