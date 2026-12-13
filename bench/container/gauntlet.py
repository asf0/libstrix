# SPDX-License-Identifier: GPL-3.0-only
"""Multi-suite quantization gauntlet against a served strix-vllm recipe.

Runs four orthogonal evaluations against a single served recipe on port 18200
(or compares two saved result files with paired exact McNemar tests):

  * humaneval : OpenAI HumanEval (164 code problems), isolated subprocess exec
  * ifeval    : Google IFEval (541 prompts, 25 deterministic format/constraint checks)
  * math500   : HuggingFaceH4/MATH-500 (500 math problems, optional thinking ON)
  * niah      : Needle-in-a-Haystack passkey retrieval across long context depths

Usage:
    python bench/container/gauntlet.py qwen4-35b-a3b-gptq-int4.yaml --out out.json
    python bench/container/gauntlet.py qwen4-35b-a3b.yaml --suites humaneval,ifeval
    python bench/container/gauntlet.py --compare bf16.json g16.json
    python bench/container/gauntlet.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------------------
# Helpers & statistics
# ---------------------------------------------------------------------------


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Questions only a got right, only b got right, two-sided exact p."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p


def response_text(resp: dict, allow_reasoning_fallback: bool = False) -> tuple[str, str, int]:
    """Return (text, finish_reason, completion_tokens) from /v1/chat/completions."""
    if "choices" not in resp or not resp["choices"]:
        return "", "error", 0
    ch = resp["choices"][0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    text = content if (content.strip() or not allow_reasoning_fallback) else reasoning
    usage = resp.get("usage") or {}
    return text, str(ch.get("finish_reason") or ""), int(usage.get("completion_tokens") or 0)


# ---------------------------------------------------------------------------
# HumanEval grader
# ---------------------------------------------------------------------------


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    """Extract Python solution and combine cleanly with the HumanEval prompt."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    code = blocks[0] if blocks else text.strip()
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.M):
        # Preserve helper imports from prompt while replacing function stub.
        return f"{prompt.split('def ')[0]}{code}\n"
    lines = code.splitlines()
    if lines and lines[0] and not lines[0].startswith((" ", "\t")):
        code = "\n".join(f"    {ln}" if ln.strip() else "" for ln in lines)
    return f"{prompt}{code}\n"


def grade_humaneval(text: str, row: dict, timeout_s: float = 5.0) -> bool:
    """Execute HumanEval test harness in a sandboxed child Python process."""
    full_code = (
        extract_python_code(text, row["prompt"], row["entry_point"])
        + "\n"
        + row["test"]
        + f"\ncheck({row['entry_point']})\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


# ---------------------------------------------------------------------------
# IFEval 25-instruction deterministic verifiers
# ---------------------------------------------------------------------------


def _count_sentences(text: str) -> int:
    import nltk

    return len(nltk.sent_tokenize(text))


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def _check_relation(count: int, target: int, relation: str) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"unknown IFEval relation: {relation!r}")


def check_ifeval_instruction(text: str, iid: str, kw: dict) -> bool:
    """Verify one google/IFEval instruction ID against response text."""
    s = text.strip()
    if iid == "change_case:capital_word_frequency":
        caps = sum(1 for w in _words(text) if w.isupper())
        return _check_relation(caps, int(kw["capital_frequency"]), kw["capital_relation"])
    if iid == "change_case:english_capital":
        return text.isupper()
    if iid == "change_case:english_lowercase":
        return text.islower()
    if iid == "combination:repeat_prompt":
        return s.lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "combination:two_responses":
        parts = [p.strip() for p in s.split("******")]
        valid = [p for p in parts if p]
        return len(parts) == 2 and len(valid) == 2 and valid[0] != valid[1]
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\]]+\]", text)) >= int(kw["num_placeholders"])
    if iid == "detectable_content:postscript":
        marker = kw["postscript_marker"].strip().lower()
        if marker.startswith("p.s"):
            pat = r"\bp\.\s?s\."
        elif marker.startswith("p.p.s"):
            pat = r"\bp\.\s?p\.\s?s\."
        else:
            pat = re.escape(marker)
        return bool(re.search(pat, text, flags=re.I))
    if iid == "detectable_format:constrained_response":
        return any(
            opt in s
            for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        )
    if iid == "detectable_format:json_format":
        cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", s, flags=re.I | re.S).strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if iid == "detectable_format:multiple_sections":
        spl = re.escape(kw["section_spliter"].strip())
        hits = re.findall(rf"{spl}\s+\d+", text)
        return len(hits) >= int(kw["num_sections"])
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*\*[^*].*$|^\s*-[^-].*$", text, flags=re.M)
        return len(bullets) == int(kw["num_bullets"])
    if iid == "detectable_format:number_highlighted_sections":
        spans = re.findall(r"\*\*?([^\*\n]+)\*\*?", text)
        return len(spans) >= int(kw["num_highlights"])
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^\n<>]+>>", text))
    if iid == "keywords:existence":
        return all(bool(re.search(re.escape(w), text, flags=re.I)) for w in kw["keywords"])
    if iid == "keywords:forbidden_words":
        return not any(
            bool(re.search(r"\b" + re.escape(w) + r"\b", text, flags=re.I))
            for w in kw["forbidden_words"]
        )
    if iid == "keywords:frequency":
        cnt = len(re.findall(re.escape(kw["keyword"]), text, flags=re.I))
        return _check_relation(cnt, int(kw["frequency"]), kw["relation"])
    if iid == "keywords:letter_frequency":
        cnt = text.lower().count(kw["letter"].lower())
        return _check_relation(cnt, int(kw["let_frequency"]), kw["let_relation"])
    if iid == "language:response_language":
        from langdetect import DetectorFactory, LangDetectException, detect

        DetectorFactory.seed = 0
        try:
            return detect(text) == kw["language"]
        except LangDetectException:
            return False
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
        n_req = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        if len(paras) != n_req or nth < 1 or nth > len(paras):
            return False
        words = _words(paras[nth - 1])
        return bool(words) and words[0].lower() == kw["first_word"].strip().lower()
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in s.split("***")]
        if len(paras) > 1 and not paras[-1]:
            paras = paras[:-1]
        non_empty = [p for p in paras if p]
        return len(non_empty) == int(kw["num_paragraphs"]) and len(paras) == len(non_empty)
    if iid == "length_constraints:number_sentences":
        return _check_relation(_count_sentences(text), int(kw["num_sentences"]), kw["relation"])
    if iid == "length_constraints:number_words":
        return _check_relation(len(_words(text)), int(kw["num_words"]), kw["relation"])
    if iid == "punctuation:no_comma":
        return "," not in text
    if iid == "startend:end_checker":
        cleaned = s.strip('"').strip().lower()
        target = kw["end_phrase"].strip().strip('"').lower()
        return cleaned.endswith(target)
    if iid == "startend:quotation":
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    raise ValueError(f"unhandled IFEval instruction ID: {iid!r}")


def grade_ifeval(text: str, row: dict) -> tuple[bool, list[bool]]:
    """Return (all_strict_pass, per_instruction_pass)."""
    inst_hits = [
        check_ifeval_instruction(text, iid, kw or {})
        for iid, kw in zip(row["instruction_id_list"], row["kwargs"])
    ]
    return all(inst_hits), inst_hits


# ---------------------------------------------------------------------------
# MATH-500 grader
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str | None:
    """Return the content of the last balanced \\boxed{...} or \\fbox{...}."""
    last = None
    for pat in (r"\\boxed\s*\{", r"\\fbox\s*\{"):
        for m in re.finditer(pat, text):
            last = m.end()
    if last is not None:
        depth = 1
        i = last
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[last : i - 1].strip()
    m = re.search(r"####\s*([^\n]+)", text)
    return m.group(1).strip() if m else None


def _norm_math(s: str) -> str:
    s = s.strip().replace("\\$", "").replace("$", "")
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox)\s*\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace(",", "")
    return re.sub(r"\s+", "", s)


def grade_math500(text: str, gold: str) -> tuple[bool, str | None]:
    """Compare extracted boxed answer against MATH-500 gold using math_verify."""
    pred = extract_boxed(text)
    if pred is None:
        return False, None
    if _norm_math(pred) == _norm_math(gold):
        return True, pred
    from math_verify import parse, verify

    try:
        parsed_gold = parse(f"${gold}$" if "$" not in gold else gold)
        parsed_pred = parse(f"${pred}$" if "$" not in pred else pred)
        return bool(verify(parsed_gold, parsed_pred)), pred
    except Exception:
        return False, pred


# ---------------------------------------------------------------------------
# Long-context NIAH generator
# ---------------------------------------------------------------------------

_FILLER_TEMPLATES = (
    "During the morning inspection of sector {idx}, engineers logged routine pressure readings of {v1} kPa along manifold {tag}.",
    "Archival records from station {idx} note that telemetry packets arrived every {v2} milliseconds without checksum drift.",
    "Logistics manifesto entry {idx} confirms twelve crates of optical calibrations departed harbor bay {tag} before dusk.",
    "Botanical surveys near ridge {idx} measured soil moisture at {v1} percent following steady autumn rainfall across the basin.",
    "Workshop inventory slip {idx} records replacement copper windings, ceramic spacers, and gauge blocks stored in locker {tag}.",
)


def make_niah_prompt(
    depth_tokens: int,
    pos_frac: float,
    passkey: str,
    probe_id: int,
    tok_per_para: float,
) -> str:
    """Construct a long NIAH document targeting ~depth_tokens with needle at pos_frac."""
    header = (
        f"Read the archival log (probe {probe_id}) below and extract the single "
        f"secret passkey.\n\n--- BEGIN LOG {probe_id} ---\n"
    )
    footer = (
        f"\n--- END LOG {probe_id} ---\n\n"
        "What is the secret passkey mentioned in the log above? "
        "Reply with ONLY the digits of the passkey."
    )
    n_paras = max(12, int((depth_tokens - 160) / max(tok_per_para, 8.0)))
    needle_idx = max(1, min(n_paras - 1, int(round(pos_frac * n_paras))))
    needle = (
        f"URGENT VERIFICATION NOTE {probe_id}: The secret passkey for this archival "
        f"document is {passkey}. Record and remember passkey {passkey}."
    )
    paras = []
    for i in range(n_paras):
        if i == needle_idx:
            paras.append(needle)
        tmpl = _FILLER_TEMPLATES[(i + probe_id) % len(_FILLER_TEMPLATES)]
        tag = chr(ord("A") + ((i + probe_id) % 26))
        paras.append(tmpl.format(idx=probe_id * 10000 + i, v1=10 + (i * 7) % 85, v2=50 + (i * 13) % 40, tag=tag))
    return header + "\n".join(paras) + footer


# ---------------------------------------------------------------------------
# Suite runners
# ---------------------------------------------------------------------------


def run_humaneval(s, n: int, conc: int) -> dict:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    if n > 0:
        ds = ds.select(range(min(n, len(ds))))
    prefix = (
        "Complete the following Python function. Return only valid Python code inside "
        "a ```python code block implementing the function.\n\n"
    )

    def one(row: dict) -> dict:
        r = s.chat(prefix + row["prompt"], max_tokens=1024, thinking=False)
        text, finish, toks = response_text(r)
        ok = grade_humaneval(text, row)
        return {"task_id": row["task_id"], "hit": ok, "finish": finish, "tokens": toks}

    t0 = time.monotonic()
    with ThreadPoolExecutor(conc) as ex:
        rows = list(ex.map(one, ds))
    hits = [r["hit"] for r in rows]
    print(f"  HumanEval: {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.3f} ({time.monotonic()-t0:.1f}s)", flush=True)
    return {"pass": sum(hits), "total": len(hits), "acc": sum(hits) / len(hits), "hits": hits, "rows": rows}


def run_ifeval(s, n: int, conc: int) -> dict:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    if n > 0:
        ds = ds.select(range(min(n, len(ds))))

    def one(row: dict) -> dict:
        r = s.chat(row["prompt"], max_tokens=2048, thinking=False)
        text, finish, toks = response_text(r)
        ok, inst_hits = grade_ifeval(text, row)
        return {"key": row["key"], "hit": ok, "inst_hits": inst_hits, "finish": finish, "tokens": toks}

    t0 = time.monotonic()
    with ThreadPoolExecutor(conc) as ex:
        rows = list(ex.map(one, ds))
    hits = [r["hit"] for r in rows]
    inst_all = [x for r in rows for x in r["inst_hits"]]
    print(
        f"  IFEval: prompt {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.3f}, "
        f"inst {sum(inst_all)}/{len(inst_all)} = {sum(inst_all)/len(inst_all):.3f} "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "prompt_pass": sum(hits),
        "total": len(hits),
        "prompt_acc": sum(hits) / len(hits),
        "inst_pass": sum(inst_all),
        "inst_total": len(inst_all),
        "inst_acc": sum(inst_all) / len(inst_all),
        "hits": hits,
    }


def run_math500(s, n: int, thinking: bool, conc: int) -> dict:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    if 0 < n < len(ds):
        ds = ds.select(range(n))
    max_tok = 4096 if thinking else 1536
    prefix = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n"

    def one(row: dict) -> dict:
        r = s.chat(prefix + row["problem"], max_tokens=max_tok, thinking=thinking)
        text, finish, toks = response_text(r, allow_reasoning_fallback=False)
        ok, pred = grade_math500(text, row["answer"])
        return {
            "unique_id": row["unique_id"],
            "level": row["level"],
            "hit": ok,
            "pred": pred,
            "gold": row["answer"],
            "finish": finish,
            "tokens": toks,
        }

    t0 = time.monotonic()
    with ThreadPoolExecutor(conc) as ex:
        rows = list(ex.map(one, ds))
    hits = [r["hit"] for r in rows]
    trunc = sum(1 for r in rows if r["finish"] == "length")
    print(
        f"  MATH-500 (n={len(hits)}, thinking={thinking}): {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.3f} "
        f"(truncated={trunc}, {time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "pass": sum(hits),
        "total": len(hits),
        "acc": sum(hits) / len(hits),
        "thinking": thinking,
        "truncated": trunc,
        "hits": hits,
        "rows": rows,
    }


def run_niah(s, depths: list[int], positions: list[float]) -> dict:
    sample_block = "\n".join(
        tmpl.format(idx=100 + i, v1=42, v2=75, tag="Q") for i, tmpl in enumerate(_FILLER_TEMPLATES)
    )
    tok_count = s.post("/tokenize", {
        "model": s.model,
        "messages": [{"role": "user", "content": sample_block}],
        "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    })["count"]
    tok_per_para = tok_count / len(_FILLER_TEMPLATES)

    rng = random.Random(20261213)
    rows = []
    t0 = time.monotonic()
    probe_id = 1
    for depth in depths:
        for pos in positions:
            passkey = f"{rng.randint(1000000, 9999999)}"
            prompt = make_niah_prompt(depth, pos, passkey, probe_id, tok_per_para)
            r = s.chat(prompt, max_tokens=64, thinking=False)
            text, finish, _ = response_text(r)
            prompt_toks = (r.get("usage") or {}).get("prompt_tokens")
            hit = passkey in text
            rows.append({
                "probe_id": probe_id,
                "target_depth": depth,
                "pos_frac": pos,
                "prompt_tokens": prompt_toks,
                "hit": hit,
                "finish": finish,
                "reply": text.strip()[:64],
            })
            probe_id += 1
    hits = [r["hit"] for r in rows]
    by_depth = {
        str(d): sum(1 for r in rows if r["target_depth"] == d and r["hit"])
        for d in depths
    }
    print(
        f"  NIAH ({depths} x {len(positions)}): {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.3f} "
        f"by_depth={by_depth} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {"pass": sum(hits), "total": len(hits), "acc": sum(hits) / len(hits), "by_depth": by_depth, "hits": hits, "rows": rows}


# ---------------------------------------------------------------------------
# Offline grader self-test & CLI
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    """Exercise every grader offline on synthetic inputs."""
    he_row = {
        "prompt": "def add_two(a: int, b: int) -> int:\n    \"\"\"Return sum.\"\"\"\n",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        "entry_point": "add_two",
    }
    assert grade_humaneval("```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```", he_row)
    assert grade_humaneval("    return a + b", he_row)
    assert not grade_humaneval("    return a - b", he_row)
    assert not grade_humaneval("    while True: pass", he_row, timeout_s=0.3)

    assert grade_math500("Step 1... Therefore \\boxed{\\frac{1}{2}}.", "0.5")[0]
    assert not grade_math500("No box here", "3")[0]
    assert not grade_math500("\\boxed{\\frac{1}{3}}", "0.5")[0]

    assert _check_ifeval_instruction_suite()
    print("gauntlet --self-test: ALL PASSED")


def _check_ifeval_instruction_suite() -> bool:
    checks = [
        ("HELLO WORLD ok", "change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, True),
        ("ALL CAPS TEXT", "change_case:english_capital", {}, True),
        ("all lowercase text", "change_case:english_lowercase", {}, True),
        ("Say hi. Here is why.", "combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, True),
        ("First answer\n******\nSecond answer", "combination:two_responses", {}, True),
        ("Use [name] and [date].", "detectable_content:number_placeholders", {"num_placeholders": 2}, True),
        ("Done.\nP.S. Check this.", "detectable_content:postscript", {"postscript_marker": "P.S."}, True),
        ("After careful thought, My answer is yes.", "detectable_format:constrained_response", {}, True),
        ('```json\n{"a": 1}\n```', "detectable_format:json_format", {}, True),
        ("SECTION 1\na\nSECTION 2\nb", "detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, True),
        ("* one\n* two\n* three", "detectable_format:number_bullet_lists", {"num_bullets": 3}, True),
        ("Look at *this* and **that**.", "detectable_format:number_highlighted_sections", {"num_highlights": 2}, True),
        ("<<My Title>>\nBody", "detectable_format:title", {}, True),
        ("This has alpha and beta.", "keywords:existence", {"keywords": ["alpha", "beta"]}, True),
        ("Clean output.", "keywords:forbidden_words", {"forbidden_words": ["banana"]}, True),
        ("story one story two", "keywords:frequency", {"keyword": "story", "frequency": 2, "relation": "at least"}, True),
        ("a # b # c #", "keywords:letter_frequency", {"letter": "#", "let_frequency": 3, "let_relation": "at least"}, True),
        ("This is a clear English sentence for testing language detection accuracy.", "language:response_language", {"language": "en"}, True),
        ("First para.\n\nSecond weekend starts here.", "length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Second"}, True),
        ("Para 1\n***\nPara 2", "length_constraints:number_paragraphs", {"num_paragraphs": 2}, True),
        ("One sentence. Two sentences.", "length_constraints:number_sentences", {"num_sentences": 3, "relation": "less than"}, True),
        ("One two three four five.", "length_constraints:number_words", {"num_words": 5, "relation": "at least"}, True),
        ("No bad punctuation here.", "punctuation:no_comma", {}, True),
        ("Done and bye!", "startend:end_checker", {"end_phrase": "bye!"}, True),
        ('"Quoted whole reply."', "startend:quotation", {}, True),
    ]
    for text, iid, kw, expected in checks:
        got = check_ifeval_instruction(text, iid, kw)
        assert got == expected, f"IFEval self-test mismatch on {iid}: got {got}, expected {expected}"
    return True


def compare_files(path_a: str, path_b: str) -> None:
    a = json.load(open(path_a))
    b = json.load(open(path_b))
    print(f"Compare {a.get('target', path_a)} vs {b.get('target', path_b)}:")
    for suite in ("humaneval", "ifeval", "math500", "niah"):
        sa, sb = (a.get("suites") or {}).get(suite), (b.get("suites") or {}).get(suite)
        if not sa or not sb:
            continue
        ha, hb = sa["hits"], sb["hits"]
        assert len(ha) == len(hb), f"{suite} length mismatch: {len(ha)} vs {len(hb)}"
        oa, ob, p = mcnemar(ha, hb)
        print(f"  {suite:9s}: A {sum(ha)}/{len(ha)} vs B {sum(hb)}/{len(hb)}; only A {oa}, only B {ob}; McNemar p={p:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="recipe.yaml[:ENV=VAL,...]")
    ap.add_argument("--suites", default="humaneval,ifeval,math500,niah")
    ap.add_argument("--humaneval-n", type=int, default=0)
    ap.add_argument("--ifeval-n", type=int, default=0)
    ap.add_argument("--math-n", type=int, default=500)
    ap.add_argument("--math-thinking", action="store_true")
    ap.add_argument("--niah-depths", default="32768,65536,120000")
    ap.add_argument("--niah-positions", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", help="output JSON path")
    ap.add_argument("--server-log", help="save container log before teardown")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.compare:
        compare_files(*args.compare)
        return
    if not args.target:
        ap.error("target recipe is required unless --compare or --self-test is set")

    from common import Server, parse_target

    suites = [x.strip() for x in args.suites.split(",") if x.strip()]
    niah_depths = [int(x) for x in args.niah_depths.split(",") if x]
    niah_pos = [float(x) for x in args.niah_positions.split(",") if x]

    recipe, env = parse_target(args.target)
    results = {}
    print(f"Gauntlet {args.target} suites={suites}", flush=True)
    with Server(recipe, env) as s:
        if "humaneval" in suites:
            results["humaneval"] = run_humaneval(s, args.humaneval_n, args.concurrency)
        if "ifeval" in suites:
            results["ifeval"] = run_ifeval(s, args.ifeval_n, args.concurrency)
        if "math500" in suites:
            results["math500"] = run_math500(s, args.math_n, args.math_thinking, args.concurrency)
        if "niah" in suites:
            results["niah"] = run_niah(s, niah_depths, niah_pos)
        startup = s.startup_numbers()
        if args.server_log:
            with open(args.server_log, "w") as f:
                f.write(s.logs())

    out = {"target": args.target, "startup": startup, "suites": results}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
