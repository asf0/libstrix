# SPDX-License-Identifier: GPL-3.0-only
"""Start each recipe in the image and check it answers.

Per recipe: one text request; one long-prompt prefill request (>= 4096 tokens,
exercising served multimodal inputs_embeds + NPU prefill paths); one image
request (a red square) unless the recipe is `--language-model-only` or the
model takes no images; one long-prompt + image request when both vision and NPU
prefill are active (exercising non-zero deepstack_input_embeds through NPU
prefill); a tool call when the recipe sets `--tool-call-parser`, and parsed
reasoning when it sets `--reasoning-parser`; the NPU state (`npu_state`).
Prints the startup memory numbers that go into docs/docker.md. Run before
pushing an image.

    python bench/container/smoke.py                       # every recipe
    python bench/container/smoke.py --fast                # the fast tier (one recipe per coverage cell)
    python bench/container/smoke.py qwen3.8-27b-fp8-dflash2.yaml muse-glimmer-1.5-30b-gsq-dflash2.yaml
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import re
import struct
import sys
import urllib.error
import zlib

from common import RECIPES, Server, parse_target, recipe_command, recipe_env

# The fast tier: one recipe per coverage cell, cheapest first. Every entry
# owns a cell no other recipe covers, so the roster is the coverage floor
# (a broad roster): all model families (Qwen4, Qwen3.8-Flash-Next, Qwen3.6 MoE,
# Qwen3.8-27B dense, MiniCPM-V-4.7, Inkling 2 Mini, LFM2.5, Flint, Muse-Glimmer
# 1.5, gemma-4 26B/31B, Raon-1-mini, Mistral 5 NemoChonk, Nemotron-3.5-Bolt,
# Nemotron-Labs-Cascade-3, Qwen3-Embedding), all quant/kernel paths (bf16, FP8, W8A8,
# Strix-W4-G16 + W8A16 mixed, fractional_q4, MXFP4/W4, GSQ-W5), pooling runner,
# and every speculator/offload/NPU path (MTP, DFlash2, DSpark, assistant
# drafter, disk PLE offload, all 6 auto-NPU families). The full tier stays the
# default so release checks remain exhaustive.
FAST_RECIPES = [
    "qwen3-embedding-4b.yaml",                # Qwen3-Embedding; pooling runner
    "bolt-e4b.yaml",                          # Nemotron-3.5-Bolt; FP16_ACT_UNSAFE + dense_w8
    "cascade-3-30b.yaml",                     # NemotronH Cascade-3; native HIP Mamba2 + ReLU2 BF16 MoE
    "inkling-2-mini-df2.yaml",                # Inkling 2 Mini; DFlash2 draft
    "qwen4-35b-strix-w4.yaml",                # Qwen4; Strix-W4-G16; baked Depth-5 MTP; banks3 NPU
    "gemma-4-26b-fp8.yaml",                   # gemma-4-26B; assistant drafter; FP8; bf16 KV
    "gemma-4-31b-fp8-df.yaml",                # gemma-4-31B; DFlash; FP8; bf16 KV
    "lfm2.5-24b-fp8-ds.yaml",                 # LFM2.5; external DSpark draft; FP8
    "flashnext-gsq-df2.yaml",                 # Flash-Next GSQ; banks NPU; disk PLE offload
    "qwen3.8-27b-fp8-df2.yaml",               # Qwen3.8-27B dense; FP8; DFlash2; NPU
    "qwen3.6-35b-fp8-df2.yaml",               # Qwen3.6 MoE; FP8; DFlash2
    "flint-1.1-gsq-df2.yaml",                 # Flint 1.1 GSQ-W4A16; DFlash2
    "glimmer-1.5-int4-df2.yaml",              # Muse-Glimmer 1.5; fractional_q4; DFlash2; NPU down_proj
    "glimmer-1.5-strix-w5-df2.yaml",          # Muse-Glimmer 1.5; standalone baked GSQ-RCO W5/W8; DFlash2; NPU
    "minicpm-4.7-35b-fp8-ds.yaml",            # MiniCPM-V-4.7; external DSpark draft
    "raon-1-mini-df2.yaml",                   # Raon-1-mini; bf16; DFlash2; NPU
    "nemochonk-95b-strix-w5.yaml",            # Mistral 5 NemoChonk; standalone baked GSQ-RCO W5 + Depth-5 MTP; NPU
]

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}]


def red_square_png(n: int = 512) -> str:
    row = lambda y: b"\x00" + b"".join(
        b"\xdc\x14\x14" if n // 5 <= x < 4 * n // 5 and n // 5 <= y < 4 * n // 5 else b"\xff\xff\xff"
        for x in range(n))
    raw = b"".join(row(y) for y in range(n))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


LONG_PREFILL_NEEDLE = "COBALT-7429"
LONG_PREFILL_MIN_TOKENS = 4096
_HYPHEN_WS_RE = re.compile(r"\s*-\s*")


def _has_needle(text: str, needle: str = LONG_PREFILL_NEEDLE) -> bool:
    """Case-insensitive substring check for `needle`, normalizing optional
    whitespace around hyphens (e.g. 'COBALT - 7429' matches 'COBALT-7429')
    without relaxing the hyphen or exact characters."""
    return needle.lower() in _HYPHEN_WS_RE.sub("-", text.lower())


def long_prefill_prompt(
    n_lines: int = 260,
    instruction: str = "Reply with only the verification code.",
) -> str:
    """~5k-token needle-in-a-haystack prompt (>= 4096 and <= 8192 across
    BPE/tiktoken/SPM) so served smoke exercises every NPU prefill path
    (banks3/banks2/unsplit/dense) with full multimodal inputs_embeds active."""
    lines = [
        f"Entry {i:04d}: sector north-{i % 19:02d}, reading steady, archive pending."
        for i in range(1, n_lines + 1)
    ]
    lines.insert(len(lines) // 2, f"Audit notice: the verification code is {LONG_PREFILL_NEEDLE}.")
    return (
        "Read the entries below and find the verification code from the audit notice.\n"
        + "\n".join(lines)
        + f"\n{instruction}"
    )


def check_long_prefill(s: Server) -> str:
    r = s.chat(long_prefill_prompt(), max_tokens=1024)
    if "error" in r:
        return f"FAIL: {json.dumps(r)[:120]}"
    ptoks = int((r.get("usage") or {}).get("prompt_tokens") or 0)
    if ptoks < LONG_PREFILL_MIN_TOKENS:
        return f"FAIL: prompt_tokens={ptoks} < {LONG_PREFILL_MIN_TOKENS}"
    t = text_of(r)
    if not _has_needle(t):
        return f"FAIL: {t[:80]!r} (prompt_tokens={ptoks})"
    return f"ok ({ptoks} tok)"


def check_long_image(s: Server) -> str:
    """Image + >= 4096-token text prompt: exercises non-zero multimodal
    deepstack_input_embeds through NPU prefill (e.g. Qwen4 2-bank slicing)."""
    r = s.chat(
        [
            {"type": "image_url", "image_url": {"url": red_square_png()}},
            {
                "type": "text",
                "text": long_prefill_prompt(
                    instruction=(
                        "Reply with the color of the square in the image and "
                        "the verification code from the audit notice."
                    )
                ),
            },
        ],
        max_tokens=1024,
    )
    if "error" in r:
        return f"FAIL: {json.dumps(r)[:120]}"
    ptoks = int((r.get("usage") or {}).get("prompt_tokens") or 0)
    if ptoks < LONG_PREFILL_MIN_TOKENS:
        return f"FAIL: prompt_tokens={ptoks} < {LONG_PREFILL_MIN_TOKENS}"
    t = text_of(r)
    if "red" not in t.lower() or not _has_needle(t):
        return f"FAIL: {t[:80]!r} (prompt_tokens={ptoks})"
    return f"ok ({ptoks} tok)"


def text_of(r: dict) -> str:
    return (r["choices"][0]["message"].get("content") or "") if "choices" in r else ""


def npu_asked(env: dict[str, str]) -> bool:
    """The recipe or the overrides ask for NPU prefill: STRIX_NPU=1,
    STRIX_ENABLE=npu or STRIX_NPU_DIAG (and no STRIX_DISABLE=npu / all)."""
    def names(key: str) -> set[str]:
        return {s.strip() for s in env.get(key, "").split(",")}

    if names("STRIX_DISABLE") & {"npu", "all"}:
        return False
    return env.get("STRIX_NPU") == "1" or "npu" in names("STRIX_ENABLE") or bool(env.get("STRIX_NPU_DIAG"))


def npu_state(log: str, asked: bool) -> str:
    """"on", "-" (no NPU line), "off (GPU_UTIL)", "off (checkpoint)" or FAIL.
    Asked: FAIL unless the log says "npu prefill on" and never "npu prefill
    off". Not asked: FAIL on an "npu prefill off" other than the GPU_UTIL gate
    or a checkpoint the NPU path does not serve (an FP8 Qwen GDN model has no
    bf16 projections to fuse); anything else means the plugin tried the NPU on
    its own, as on the 27B at GPU_UTIL <= 0.82, and it broke."""
    lines = [ln[ln.index("libstrix: npu prefill o"):] for ln in log.splitlines() if "libstrix: npu prefill o" in ln]
    on = [ln for ln in lines if ln.startswith("libstrix: npu prefill on")]
    off = [ln for ln in lines if ln.startswith("libstrix: npu prefill off")]
    util_gate = [ln for ln in off if "leaves too little host memory" in ln]
    no_weights = [
        ln for ln in off
        if "no supported GDN projection weights" in ln
        or "no eligible BF16/fq4" in ln
        or "no bf16 K = " in ln  # Raon-1: CT checkpoints keep projections packed
    ]
    if asked:
        if off:
            return f"FAIL: {off[0][:160]}"
        return "on" if on else "FAIL: asked for the NPU, no 'npu prefill on' in the log"
    broke = [ln for ln in off if ln not in util_gate and ln not in no_weights]
    if broke:
        return f"FAIL: {broke[0][:160]}"
    if on:
        return "on"
    return "off (GPU_UTIL)" if util_gate else ("off (checkpoint)" if no_weights else "-")


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


def _is_pooling(cmd: str) -> bool:
    tokens = cmd.split()
    return "--runner=pooling" in tokens or (
        "--runner" in tokens
        and tokens[tokens.index("--runner") + 1 : tokens.index("--runner") + 2] == ["pooling"]
    )


def _check_embedding(s: Server) -> str:
    r = s.embed([
        "Instruct: Given a web search query, retrieve relevant passages\n"
        "Query: What is the capital of China?",
        "The capital of China is Beijing.",
        "Gravity is a fundamental interaction in physics.",
    ])
    data = r.get("data") or []
    if len(data) != 3:
        return f"FAIL: {json.dumps(r)[:120]}"
    embs = [item.get("embedding") or [] for item in data]
    dim = len(embs[0])
    if dim == 0 or any(len(e) != dim for e in embs):
        return f"FAIL: dims {[len(e) for e in embs]}"
    for e in embs:
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in e):
            return "FAIL: non-finite embedding"
        norm = math.sqrt(sum(x * x for x in e))
        if not 0.99 <= norm <= 1.01:
            return f"FAIL: norm {norm:.4f}"
    sim_pos, sim_neg = _cos(embs[0], embs[1]), _cos(embs[0], embs[2])
    if not sim_pos > sim_neg + 0.2:
        return f"FAIL: cos(pos)={sim_pos:.4f} <= cos(neg)={sim_neg:.4f} + 0.2"
    return "ok"


def check(target: str) -> dict:
    recipe, env = parse_target(target)
    cmd = " ".join(recipe_command(recipe))
    res: dict = {"recipe": target}
    try:
        with Server(recipe, env) as s:
            res.update(s.startup_numbers())
            res["kernels"] = s.kernels()
            if _is_pooling(cmd):
                res["embedding"] = _check_embedding(s)
            else:
                # 1024 tokens for every request: a checkpoint that always reasons first
                # (Muse-Glimmer has no switch to turn it off) needs room before its
                # answer, and Qwen3.6-35B-A3B FP8 thinks for ~600 tokens before a
                # tool call.
                t = text_of(s.chat("Reply with one word: hello.", max_tokens=1024))
                res["text"] = "ok" if "hello" in t.lower() else f"FAIL: {t[:80]!r}"
                res["long_prefill"] = check_long_prefill(s)
                if "--language-model-only" in cmd:
                    res["image"] = "text only"
                else:
                    r = s.chat([{"type": "image_url", "image_url": {"url": red_square_png()}},
                                {"type": "text", "text": "What color is the square? Answer in one word."}],
                               max_tokens=1024)
                    if "error" in r and r["error"]["code"] == 400:
                        res["image"] = "text model"
                    else:
                        t = text_of(r)
                        res["image"] = "ok" if "red" in t.lower() else f"FAIL: {t[:80]!r}"
                if res.get("image") == "ok" and npu_state(s.logs(), False) == "on":
                    res["long_image"] = check_long_image(s)
                if "--tool-call-parser" in cmd:
                    # The recipe's sampling defaults, as a chat client gets them:
                    # Sage-A1.5 greedy reasons in circles and never calls the tool.
                    # Sampled, a thinking model sometimes still runs out of tokens
                    # first (Sage: 1 in 8), so up to 3 tries.
                    for _ in range(3):
                        r = s.chat("What is the weather in Paris right now? Use the tool.",
                                   max_tokens=1024, thinking=True, recipe_sampling=True,
                                   tools=TOOLS, tool_choice="auto")
                        calls = r["choices"][0]["message"].get("tool_calls") if "choices" in r else None
                        good = bool(calls) and calls[0]["function"]["name"] == "get_weather" \
                            and "paris" in calls[0]["function"]["arguments"].lower()
                        if good:
                            break
                    res["tool_call"] = "ok" if good else f"FAIL: {json.dumps(r)[:120]}"
                if "--reasoning-parser" in cmd:
                    r = s.chat("What is 17 * 23?", max_tokens=1024, thinking=True)
                    m = r["choices"][0]["message"] if "choices" in r else {}
                    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                    res["reasoning"] = "ok" if reasoning and "391" in (m.get("content") or "") \
                        else f"FAIL: {json.dumps(m)[:120]}"
            # After the requests: a failed chain turns the NPU off mid-run.
            res["npu"] = npu_state(s.logs(), npu_asked({**recipe_env(recipe), **env}))
    except (RuntimeError, OSError, urllib.error.URLError, http.client.HTTPException) as e:
        key = "start" if "text" not in res and "embedding" not in res else "runtime"
        res[key] = f"FAIL: {str(e).splitlines()[0] if str(e) else type(e).__name__}"
        if isinstance(e, RuntimeError):
            res["log_tail"] = str(e).splitlines()[1:]  # the first error lines (the root cause), then the tail
    res["pass"] = not any(str(v).startswith("FAIL") for v in res.values())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="recipe.yaml[:ENV=VAL,...] (default: all)")
    ap.add_argument("--fast", action="store_true",
                    help=f"only the {len(FAST_RECIPES)}-recipe fast tier (every family, "
                         "quantization path and speculator; takes no targets)")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.fast and args.targets:
        ap.error("--fast takes no recipe targets: the fast tier is a fixed roster")
    targets = args.targets or (
        FAST_RECIPES
        if args.fast
        else sorted(p.name for p in RECIPES.glob("*.yaml") if p.name != "common.yaml"))
    results = []
    for t in targets:
        r = check(t)
        results.append(r)
        print(json.dumps(r), flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)
    failed = [r["recipe"] for r in results if not r["pass"]]
    print(f"{len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
