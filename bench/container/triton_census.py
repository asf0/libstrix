# SPDX-License-Identifier: GPL-3.0-only
"""Triton launch census: which Triton kernels run in each shipped recipe, and
what they cost (P6 Phase 0, .py2cpp/p6-triton-to-hip-plan.md).

Per recipe target (`recipe.yaml[:ENV=VAL,...]`, as smoke.py and spec_equiv.py)
the tool starts the recipe in its own compose project with `--enforce-eager`
(through EXTRA_ARGS), a bind-mounted hook (bench/container/census_hook/
sitecustomize.py, appended to the image's PYTHONPATH) that counts and times
every Triton launch per phase, and walks the engine through these phases:

    p1  2k-token prefill, max_tokens 1
    p2  follow-up on the same prefix, about 40 uncached tokens (the 17-63
        attention band); a fresh 40-token prompt when prefix caching is off
    p3  64 decode tokens at batch 1 (counted from the first token on)
    p4  8 concurrent requests x 64 tokens (counted from when all have started);
        covers speculative verify at batch 8 where the recipe speculates
    p5  one image request (recipes that take images)

after one unmeasured warm-up pass of all of them. Output per recipe:
`<out>/<recipe>.json`; then `<out>/matrix.md`: kernel x recipe x phase
(launches, total ms; ms per step in p3/p4) with the inventory row of each
kernel (triton_census_rows.json: C1, B2, ...; C14 and C15 are "allowed").

    MODELS=/mnt/8tb-usb/models IMAGE=strix-vllm:main-4f20216 GPU_UTIL=0.80 \
        python bench/container/triton_census.py qwen3.8-27b.yaml raon-1-mini.yaml --out /tmp/census

    python bench/container/triton_census.py --render /tmp/census    # matrix only
    python bench/container/triton_census.py --allowlist             # the allowlist, flat
    python bench/container/triton_census.py --check-rows SITE_PACKAGES_DIR...   # CPU: rule coverage

Exit codes: 0 done; 1 a recipe did not start, or another job holds the GPU;
3 the hook recorded no launch at all (dead hook); 4 a request failed; 5 the hook
counts launches but has no timing, or raised errors (reported with its first error).

Times are CUDA-event pairs around each launch in eager mode. A launch that
finds the GPU idle includes its enqueue latency, so small kernels read high
(`event_floor_ms` is the cost of an empty pair); use them to rank, and take
the 3 % step share from graph-mode timings (HOTPROF / hot-A/B).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import common
from common import RECIPES, Server, parse_target, recipe_command, recipe_env

HERE = Path(__file__).resolve().parent
HOOK_DIR = HERE / "census_hook"
ROWS_FILE = HERE / "triton_census_rows.json"

PHASES = ["p1", "p2", "p3", "p4", "p5"]
PHASE_TITLES = {
    "p1": "2k prefill (max_tokens 1)",
    "p2": "follow-up turn, ~40 uncached tokens on a cached prefix",
    "p3": "64 decode tokens, batch 1 (ms per step)",
    "p4": "8 requests x 64 tokens (ms per step)",
    "p5": "one image request",
}
STATUS_ORDER = ["todo", "fallback", "unlisted", "deferred", "allowed"]
DEFAULT_EXTRA_ARGS = "--enable-per-request-metrics --enable-prompt-tokens-details"
EXIT_HOOK_DEAD = 3
EXIT_REQUEST = 4
EXIT_HOOK_BROKEN = 5


# --- classification ----------------------------------------------------------

def load_rows(path: Path = ROWS_FILE) -> dict:
    return json.loads(Path(path).read_text())


def classify(rows: dict, module: str, name: str, recipe: str = "") -> dict | None:
    """The first row with a match entry that fits (fnmatch on module and name,
    and optional per-row recipe patterns when `recipe` is given)."""
    for row in rows["rows"]:
        if recipe and "recipes" in row:
            if not any(fnmatch.fnmatchcase(recipe, pat) for pat in row["recipes"]):
                continue
        for m in row["match"]:
            if "module" in m and not fnmatch.fnmatchcase(module or "", m["module"]):
                continue
            if "name" in m and not fnmatch.fnmatchcase(name, m["name"]):
                continue
            return row
    return None


def kernel_class(rows: dict, module: str, name: str, recipe: str = "") -> tuple[str, str]:
    """(row id, status); ("-", "unlisted") when no row matches."""
    row = classify(rows, module, name, recipe=recipe)
    return (row["id"], row["status"]) if row else ("-", "unlisted")


def allowlist(rows: dict) -> list[dict]:
    """The allowed name patterns as flat data: one entry per match of an
    `allowed` or `deferred` row (what a smoke.py check would let through)."""
    out = []
    for row in rows["rows"]:
        if row["status"] in ("allowed", "deferred"):
            for m in row["match"]:
                out.append({"row": row["id"], "status": row["status"],
                            "module": m.get("module", "*"), "name": m.get("name", "*")})
    return out


# --- aggregation -------------------------------------------------------------

def merge_outputs(outs: list[dict]) -> dict:
    """Merge the per-process dumps of the hook into
    {(module, name): {phase: {n, ms, min_ms, max_ms}}}, plus process info."""
    kernels: dict[tuple[str, str], dict[str, dict]] = {}
    procs, floors = [], []
    for o in outs:
        procs.append({k: o.get(k) for k in ("pid", "argv0", "timing", "errors", "first_error")})
        if o.get("floor_ms") is not None:
            floors.append(o["floor_ms"])
        for phase, module, name, n, ms, mn, mx in o["counts"]:
            d = kernels.setdefault((module, name), {}).setdefault(
                phase, {"n": 0, "ms": 0.0, "min_ms": None, "max_ms": 0.0})
            d["n"] += n
            d["ms"] += ms
            if n and ms:   # min/max exist only for timed launches
                d["min_ms"] = mn if d["min_ms"] is None else min(d["min_ms"], mn)
                d["max_ms"] = max(d["max_ms"], mx)
    return {"kernels": kernels, "processes": procs, "event_floor_ms": floors}


def kernel_list(merged: dict, rows: dict) -> list[dict]:
    out = []
    for (module, name), phases in sorted(merged["kernels"].items()):
        row_id, status = kernel_class(rows, module, name)
        out.append({"module": module, "name": name, "row": row_id, "status": status,
                    "phases": {p: {"n": d["n"], "ms": round(d["ms"], 4),
                                   "min_ms": None if d["min_ms"] is None else round(d["min_ms"], 5),
                                   "max_ms": round(d["max_ms"], 4)} for p, d in sorted(phases.items())}})
    return out


# --- matrix ------------------------------------------------------------------

def short_module(module: str) -> str:
    return re.sub(r"^(vllm|strix_vllm)\.", lambda m: m.group(1)[0] + ":", module or "?")


def phase_steps(res: dict, phase: str) -> int | None:
    return (res.get("phases", {}).get(phase) or {}).get("steps") or None


def cell(res: dict, k: dict, phase: str) -> str:
    d = k["phases"].get(phase)
    if not d:
        return ""
    if phase in ("p3", "p4"):
        steps = phase_steps(res, phase)
        if steps:
            return f"{d['n'] / steps:.1f}/st {d['ms'] / steps:.3f}"
    return f"{d['n']} / {d['ms']:.2f}"


def render_matrix(results: list[dict], rows: dict) -> str:
    """The markdown matrix from per-recipe result dicts (classified again with
    `rows`, so the rule file can change without rerunning)."""
    results = sorted(results, key=lambda r: r["recipe"])
    labels = {r["recipe"]: f"R{i + 1:02d}" for i, r in enumerate(results)}
    for r in results:
        for k in r["kernels"]:
            k["row"], k["status"] = kernel_class(rows, k["module"], k["name"], recipe=r["recipe"])
    lines = ["# Triton launch census", ""]
    meta = {(r.get("image"), r.get("date")) for r in results}
    lines.append("Image / date: " + "; ".join(f"{i} {d}" for i, d in sorted(meta, key=str)) + ". "
                 "Eager mode (`--enforce-eager`), greedy requests. Times are CUDA-event pairs per launch "
                 "(enqueue latency included for kernels that find the GPU idle: read small kernels as upper "
                 "bounds); graph-mode step shares come from HOTPROF / hot-A/B.")
    lines += ["", "| label | recipe | speculates | image phase | kv tokens |", "| --- | --- | --- | --- | --- |"]
    for r in results:
        lines.append(f"| {labels[r['recipe']]} | {r['recipe']} | {r.get('speculates', '')} | "
                     f"{(r.get('phases', {}).get('p5') or {}).get('skipped', 'ran' if 'p5' in r.get('phases', {}) else '-')} | "
                     f"{(r.get('startup') or {}).get('kv_tokens', '')} |")

    # Per-recipe phase facts.
    lines += ["", "## Phases", "",
              "| recipe | phase | wall s | steps | prompt tok | cached tok | uncached tok | out tok | note |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        for p in PHASES:
            ph = r.get("phases", {}).get(p)
            if not ph:
                continue
            unc = ph.get("uncached_tokens")
            lines.append(f"| {labels[r['recipe']]} | {p} | {ph.get('wall_s', '')} | {ph.get('steps') or ''} | "
                         f"{ph.get('prompt_tokens', '')} | {ph.get('cached_tokens', '')} | "
                         f"{'' if unc is None else unc} | {ph.get('completion_tokens', '')} | {ph.get('note', ph.get('skipped', ''))} |")

    # Kernel summary.
    summary: dict[tuple[str, str], dict] = {}
    for r in results:
        for k in r["kernels"]:
            s = summary.setdefault((k["module"], k["name"]), {"row": k["row"], "status": k["status"],
                                                               "recipes": set(), "extra": set(), "launches": 0})
            seen = {p for p, d in k["phases"].items() if d["n"]}
            if seen & set(PHASES):
                s["recipes"].add(labels[r["recipe"]])
                s["launches"] += sum(k["phases"][p]["n"] for p in PHASES if p in k["phases"])
            elif seen:
                s["extra"].add(labels[r["recipe"]])   # startup / warm-up / probe only
    order = {s: i for i, s in enumerate(STATUS_ORDER)}
    lines += ["", "## Kernels by status", "",
              "Recipes: where the kernel launched in p1-p5; in brackets, where only start-up, warm-up or a "
              "probe request launched it.", "",
              "| status | row | kernel | module | recipes | launches p1-p5 |", "| --- | --- | --- | --- | --- | --- |"]
    for (module, name), s in sorted(summary.items(),
                                    key=lambda kv: (order[kv[1]["status"]], kv[1]["row"], -len(kv[1]["recipes"]), kv[0])):
        rec = ", ".join(sorted(s["recipes"])) + (f" [{', '.join(sorted(s['extra']))}]" if s["extra"] else "")
        lines.append(f"| {s['status']} | {s['row']} | `{name}` | {short_module(module)} | {rec} | {s['launches']} |")

    # Row coverage: the decision table.
    lines += ["", "## Inventory rows", "",
              "Largest per-recipe cost over the recipes that ran the row's kernels: p1, p2 total ms; "
              "p3, p4 ms per step (the recipe label in brackets).", "",
              "| row | status | title | recipes | p1 ms | p2 ms | p3 ms/step | p4 ms/step |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    row_meta = {row["id"]: row for row in rows["rows"]}
    by_row: dict[str, dict] = {}
    for r in results:
        per: dict[str, dict[str, float]] = {}
        for k in r["kernels"]:
            for p, d in k["phases"].items():
                steps = phase_steps(r, p) if p in ("p3", "p4") else None
                per.setdefault(k["row"], {}).setdefault(p, 0.0)
                per[k["row"]][p] += d["ms"] / steps if steps else d["ms"]
        for rid, ph in per.items():
            b = by_row.setdefault(rid, {"recipes": set(), "best": {}})
            if any(k["row"] == rid and any(k["phases"].get(p, {}).get("n") for p in PHASES) for k in r["kernels"]):
                b["recipes"].add(labels[r["recipe"]])
            for p in PHASES:
                if p in ph and ph[p] > b["best"].get(p, (0, ""))[0]:
                    b["best"][p] = (ph[p], labels[r["recipe"]])
    for rid in sorted(by_row, key=lambda x: (order[(row_meta.get(x) or {"status": "unlisted"})["status"]], x)):
        meta_row = row_meta.get(rid)
        best = by_row[rid]["best"]
        f = lambda p, w=2: f"{best[p][0]:.{w}f} [{best[p][1]}]" if p in best else ""  # noqa: E731
        lines.append(f"| {rid} | {(meta_row or {}).get('status', 'unlisted')} | {(meta_row or {}).get('title', 'not in the inventory')} | "
                     f"{', '.join(sorted(by_row[rid]['recipes']))} | {f('p1')} | {f('p2')} | {f('p3', 3)} | {f('p4', 3)} |")

    # Triton share of the phase wall time.
    lines += ["", "## Triton time against phase wall time (eager)", "",
              "Sum of the event-timed launches of all kernels, and of the non-allowed ones (everything except "
              "C14/C15), against the client's wall time of the phase.", "",
              "| recipe | phase | triton ms | non-allowed ms | wall ms | share | non-allowed share |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        for p in PHASES:
            ph = r.get("phases", {}).get(p)
            if not ph or not ph.get("wall_s"):
                continue
            tot = sum(k["phases"][p]["ms"] for k in r["kernels"] if p in k["phases"])
            na = sum(k["phases"][p]["ms"] for k in r["kernels"] if p in k["phases"] and k["status"] != "allowed")
            wall = ph["wall_s"] * 1000
            lines.append(f"| {labels[r['recipe']]} | {p} | {tot:.1f} | {na:.1f} | {wall:.0f} | {tot / wall:.1%} | {na / wall:.1%} |")

    # Per-phase kernel x recipe tables.
    for p in PHASES:
        ks = sorted({(k["module"], k["name"]) for r in results for k in r["kernels"] if k["phases"].get(p, {}).get("n")})
        if not ks:
            continue
        unit = "launches per step, ms per step" if p in ("p3", "p4") else "launches / total ms"
        lines += ["", f"## {p}: {PHASE_TITLES[p]}", "", f"Cells: {unit}.", "",
                  "| kernel | module | class | " + " | ".join(labels[r["recipe"]] for r in results) + " |",
                  "| --- | --- | --- | " + " | ".join("---" for _ in results) + " |"]
        info = {(k["module"], k["name"]): k for r in results for k in r["kernels"]}
        for module, name in sorted(ks, key=lambda t: (order[info[t]["status"]], info[t]["row"], t[1])):
            k0 = info[(module, name)]
            cells = []
            for r in results:
                kk = next((k for k in r["kernels"] if (k["module"], k["name"]) == (module, name)), None)
                cells.append(cell(r, kk, p) if kk else "")
            lines.append(f"| `{name}` | {short_module(module)} | {k0['row']} ({k0['status']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def unexpected(results: list[dict], rows: dict) -> list[tuple[str, str, str, str]]:
    """(recipe, module, name, status) of kernels in p1-p5 whose status is not
    allowed or deferred: what a smoke check would fail on once Tier 1-2 are done."""
    out = []
    for r in results:
        for k in r["kernels"]:
            _, status = kernel_class(rows, k["module"], k["name"])
            if status not in ("allowed", "deferred") and any(k["phases"].get(p, {}).get("n") for p in PHASES):
                out.append((r["recipe"], k["module"], k["name"], status))
    return out


# --- rule coverage (CPU) -----------------------------------------------------

def scan_jit_names(roots: list[str]) -> list[tuple[str, str]]:
    """(dotted module, function name) of every @triton.jit / autotune function
    under the given site-packages style roots."""
    import ast

    out = []
    for root in map(Path, roots):
        for p in root.rglob("*.py"):
            try:
                src = p.read_text(encoding="utf8")
                if "triton" not in src:
                    continue
                tree = ast.parse(src)
            except (OSError, SyntaxError, UnicodeDecodeError):
                continue
            mod = ".".join(p.relative_to(root.parent).with_suffix("").parts)
            mod = mod.removesuffix(".__init__")
            for n in ast.walk(tree):
                if isinstance(n, ast.FunctionDef) and any("jit" in ast.unparse(d).split("(")[0] for d in n.decorator_list):
                    out.append((mod, n.name))
    return out


def check_rows(roots: list[str], rows: dict) -> str:
    names = scan_jit_names(roots)
    by_status: dict[str, int] = {}
    unlisted = []
    ambiguous: dict[str, set[str]] = {}
    for mod, name in names:
        rid, status = kernel_class(rows, mod, name)
        by_status[status] = by_status.get(status, 0) + 1
        if status == "unlisted":
            unlisted.append((mod, name))
        ambiguous.setdefault(name, set()).add(rid)
    lines = [f"{len(names)} jit functions; by status: {json.dumps(by_status)}"]
    amb = {n: sorted(r) for n, r in ambiguous.items() if len(r - {"-"}) > 1}
    lines.append(f"names that classify to more than one row ({len(amb)}): " + json.dumps(amb, sort_keys=True)[:2000])
    lines.append("unlisted, by module:")
    mods: dict[str, int] = {}
    for mod, _ in unlisted:
        mods[mod] = mods.get(mod, 0) + 1
    lines += [f"  {n:4d} {m}" for m, n in sorted(mods.items(), key=lambda kv: -kv[1])[:60]]
    return "\n".join(lines)


def hook_health(outs: list[dict]) -> tuple[str, str]:
    """("ok" | "dead" | "broken", detail) from the hook dumps after the warm-up
    pass: a dead hook launched nothing; a broken one counts launches but has
    no event timing, or raised errors (silently lost counts)."""
    launching = [o for o in outs if any(r[3] for r in o["counts"])]
    if not launching:
        return "dead", f"no Triton launch recorded in {len(outs)} process(es)"
    errs = [o for o in launching if o.get("errors")]
    if errs:
        return "broken", f"{sum(o['errors'] for o in errs)} hook error(s) in pid {errs[0]['pid']}: {errs[0].get('first_error')}"
    if not any(r[4] > 0 for o in launching for r in o["counts"]):
        return "broken", ("launches counted but no event time in any process "
                          f"(timing flags {[o.get('timing') for o in launching]}, first error: {launching[0].get('first_error')!r})")
    return "ok", ""


def empty_module_share(outs: list[dict]) -> float:
    """Share of launches (outside Inductor glue, which has no Python kernel
    object) that arrived without a defining module: a launch path that skips
    JITFunction.run."""
    tot = empty = 0
    for o in outs:
        for _, module, name, n, *_ in o["counts"]:
            if name.startswith("triton_"):
                continue
            tot += n
            if not module:
                empty += n
    return empty / tot if tot else 0.0


# --- the run -----------------------------------------------------------------

class Marker:
    """The phase marker file the hook polls, and the dumps it writes."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.seq = 0

    def set(self, phase: str) -> int:
        self.seq += 1
        tmp = self.dir / "marker.tmp"
        tmp.write_text(f"{self.seq} {phase}\n")
        os.replace(tmp, self.dir / "marker")
        return self.seq

    def outputs(self) -> list[dict]:
        outs = []
        for p in sorted(self.dir.glob("out-*.json")):
            try:
                outs.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                pass   # being replaced: the next read gets it
        return outs

    def wait(self, seq: int, timeout: float = 20.0) -> bool:
        """Until every live hook process has seen marker `seq` and flushed."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            alive = [o for o in self.outputs() if time.time() - o["ts"] < 4.0]
            if alive and all(o["seen_seq"] >= seq for o in alive):
                return True
            time.sleep(0.05)
        print(f"census: marker {seq} not acknowledged in {timeout:.0f} s", file=sys.stderr, flush=True)
        return False

    def phase(self, phase: str) -> int:
        seq = self.set(phase)
        self.wait(seq)
        return seq


WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue "
         "side kind head house service friend father power hour game line end member law car city community "
         "name president team minute idea kid body information back parent face others level office door health "
         "person art war history party result change morning reason research girl guy moment air teacher force "
         "education river garden bridge market window letter mountain forest island engine paper music ocean").split()


def words(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    out = [rng.choice(WORDS) for _ in range(n)]
    for i in range(10, n, 11):
        out[i] += "."
    return out


def fit_text(count, seed: int, target: int) -> str:
    """Text of about `target` tokens: the largest word count whose token count
    stays within the target (`count` tokenizes through the served model)."""
    ws = words(seed, target * 2 + 8)
    lo, hi = 1, len(ws)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(" ".join(ws[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(ws[:lo])


class Census:
    def __init__(self, s: Server, marker: Marker):
        self.s = s
        self.m = marker
        self.errors: list[str] = []

    def count(self, text: str) -> int:
        r = self.s.post("/tokenize", {"model": self.s.model, "prompt": text})
        if "count" in r:
            return r["count"]
        return int(len(text.split()) * 1.4)

    def steps(self) -> float:
        return self.s.metric("vllm:iteration_tokens_total_count")

    def spec(self) -> tuple[float, float]:
        return (self.s.metric("vllm:spec_decode_num_drafts_total"),
                self.s.metric("vllm:spec_decode_num_accepted_tokens_total"))

    def completion(self, prompt: str, max_tokens: int, **extra) -> dict:
        body = {"model": self.s.model, "prompt": prompt, "max_tokens": max_tokens, **Server.GREEDY, **extra}
        return self.s.post("/v1/completions", body)

    def stream(self, prompts: list[str], max_tokens: int, phase: str) -> dict:
        """Requests at once, streamed. The marker is `<phase>pre` until every
        stream has its first token (the prompts' own prefill), then `phase`."""
        started = [threading.Event() for _ in prompts]
        outs: list[dict] = [{} for _ in prompts]

        def one(i: int) -> None:
            body = {"model": self.s.model, "prompt": prompts[i], "max_tokens": max_tokens, "min_tokens": max_tokens,
                    "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}, **Server.GREEDY}
            req = urllib.request.Request(self.s.base + "/v1/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    for raw in r:
                        line = raw.decode().strip()
                        if not line.startswith("data:") or line.endswith("[DONE]"):
                            continue
                        ev = json.loads(line[5:])
                        if ev.get("usage"):
                            outs[i]["usage"] = ev["usage"]
                        if ev.get("choices"):
                            started[i].set()
            except Exception as e:  # noqa: BLE001
                outs[i]["error"] = repr(e)[:200]
            finally:
                started[i].set()

        self.m.phase(phase + "pre")
        threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for t in threads:
            t.start()
        for e in started:
            e.wait(900)
        self.m.set(phase)
        steps0, spec0, t0 = self.steps(), self.spec(), time.time()
        for t in threads:
            t.join()
        wall = time.time() - t0
        steps1, spec1 = self.steps(), self.spec()
        err = [o["error"] for o in outs if "error" in o]
        if err:
            self.errors.append(f"{phase}: {err[0]}")
        toks = sum((o.get("usage") or {}).get("completion_tokens", 0) for o in outs)
        return {"wall_s": round(wall, 3), "steps": int(steps1 - steps0) or None, "completion_tokens": toks,
                "spec_drafts": spec1[0] - spec0[0], "spec_accepted": spec1[1] - spec0[1],
                **({"note": f"error: {err[0]}"} if err else {})}

    def single(self, phase: str, prompt: str, max_tokens: int = 1) -> dict:
        self.m.phase(phase)
        steps0, t0 = self.steps(), time.time()
        r = self.completion(prompt, max_tokens)
        wall = time.time() - t0
        if "error" in r:
            self.errors.append(f"{phase}: {str(r['error'])[:200]}")
            return {"wall_s": round(wall, 3), "note": f"error: {str(r['error'])[:120]}"}
        u = r.get("usage", {})
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        return {"wall_s": round(wall, 3), "steps": int(self.steps() - steps0) or None,
                "prompt_tokens": u.get("prompt_tokens"), "cached_tokens": cached,
                "uncached_tokens": None if cached is None else u.get("prompt_tokens", 0) - cached,
                "completion_tokens": u.get("completion_tokens")}

    def image(self, phase: str, cmd: str, seed: int = 0) -> dict:
        import base64
        import struct
        import zlib

        if "--language-model-only" in cmd:
            return {"skipped": "text only"}
        # Vary pixel content by seed so warmup and measured passes do not hit
        # vLLM's multimodal encoder cache and hide vision Triton kernels.
        n = 512
        rgb = bytes(((220 + seed * 17) & 0xFF, (20 + seed * 31) & 0xFF, (20 + seed * 13) & 0xFF))
        row = lambda y: b"\x00" + b"".join(  # noqa: E731
            rgb if n // 5 <= x < 4 * n // 5 and n // 5 <= y < 4 * n // 5 else b"\xff\xff\xff"
            for x in range(n)
        )
        raw = b"".join(row(y) for y in range(n))
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)  # noqa: E731
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        content = [{"type": "image_url", "image_url": {"url": url}},
                   {"type": "text", "text": "What color is the square? Answer in one word."}]
        self.m.phase(phase)
        steps0, t0 = self.steps(), time.time()
        r = self.s.chat(content, max_tokens=8)
        wall = time.time() - t0
        if "error" in r:
            if r["error"].get("code") == 400:
                return {"skipped": "text model"}
            self.errors.append(f"{phase}: {str(r['error'])[:200]}")
            return {"wall_s": round(wall, 3), "note": f"error: {str(r['error'])[:120]}"}
        u = r.get("usage", {})
        return {"wall_s": round(wall, 3), "steps": int(self.steps() - steps0) or None,
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}

    def walk(self, tag: str, seed: int, cmd: str) -> dict:
        """The five phases. `tag` prefixes the marker names of an unmeasured
        warm-up pass ("warm"); "" measures."""
        ph: dict[str, dict] = {}
        name = lambda p: (tag + p) if tag else p  # noqa: E731
        base = self.count
        prefix = fit_text(base, seed, 2000)
        p1 = self.single(name("p1"), prefix)
        ph["p1"] = p1

        # p2: tune the tail until the uncached part lands in 17-63 tokens.
        tail_tokens, probes = 40, []
        mode = "cached"
        for attempt in range(3):
            tail = fit_text(base, seed + 100 + attempt, tail_tokens)
            probe = self.single(name("p2probe"), prefix + " " + tail)
            probes.append({"tail_tokens": tail_tokens, "uncached": probe.get("uncached_tokens"),
                           "cached": probe.get("cached_tokens")})
            unc, cached = probe.get("uncached_tokens"), probe.get("cached_tokens")
            if not cached:
                mode = "fresh"
                break
            if 17 <= unc <= 63:
                break
            tail_tokens = max(1, tail_tokens + 40 - unc)
        if mode == "cached":
            p2 = self.single(name("p2"), prefix + " " + fit_text(base, seed + 200, tail_tokens))
            p2["note"] = f"probes {json.dumps(probes)}"
        else:
            p2 = self.single(name("p2"), fit_text(base, seed + 300, 40))
            p2["note"] = "no prefix hit (cached_tokens 0): a fresh 40-token prompt instead"
        unc = p2.get("uncached_tokens")
        if unc is not None and not 17 <= unc <= 63:
            p2["note"] += f"; uncached {unc} is outside 17-63"
        ph["p2"] = p2

        story = ["Write a long story about a lighthouse keeper who finds a map.",
                 "Explain, step by step, how a compiler turns source code into a program.",
                 "Describe the history of the printing press and its effects on Europe.",
                 "Write a detailed guide to growing tomatoes on a small balcony.",
                 "Tell a story about two robots learning to cook dinner together.",
                 "Explain how tides work and why there are two a day on most coasts.",
                 "Write an essay on why bridges are built as arches and as suspension spans.",
                 "Give a long walk-through of how to plan a week of travel across Japan."]
        ph["p3"] = self.stream(story[:1], 64, name("p3"))
        ph["p4"] = self.stream(story, 64, name("p4"))
        ph["p5"] = self.image(name("p5"), cmd, seed=seed)
        return ph


def image_pythonpath(image: str) -> str:
    out = subprocess.run(["docker", "image", "inspect", image, "--format", "{{range .Config.Env}}{{println .}}{{end}}"],
                         capture_output=True, text=True, check=True).stdout
    return next((ln.split("=", 1)[1] for ln in out.splitlines() if ln.startswith("PYTHONPATH=")), "")


def census_overlay(recipe: str, out_dir: Path, census_dir: Path, image: str) -> Path:
    """Compose overlay: the hook dir (read-only) and the census dir (read-write)
    mounted, PYTHONPATH extended (never replaced: the image's holds amdsmi)."""
    import yaml

    svc = next(iter(yaml.safe_load(open(RECIPES / recipe.split("+")[0]))["services"]))
    pp = ":".join(p for p in (image_pythonpath(image), "/census_hook") if p)
    path = out_dir / f"overlay-{svc}.yaml"
    path.write_text(
        "services:\n"
        f"  {svc}:\n"
        "    volumes:\n"
        f"      - {HOOK_DIR}:/census_hook:ro\n"
        f"      - {census_dir}:/census\n"
        "    environment:\n"
        f"      PYTHONPATH: {pp}\n"
        "      STRIX_CENSUS: /census\n")
    return path


def census_one(target: str, out_dir: Path, rows: dict, warm: bool = True) -> int:
    recipe, over = parse_target(target)
    image = over.get("IMAGE") or os.environ.get("IMAGE", "strix-vllm:test")
    census_dir = out_dir / f"run-{Path(recipe).stem}"
    if census_dir.exists():
        for f in census_dir.iterdir():
            f.unlink()
    census_dir.mkdir(parents=True, exist_ok=True)
    census_dir.chmod(0o777)
    overlay = census_overlay(recipe, out_dir, census_dir, image)
    extra = over.get("EXTRA_ARGS", os.environ.get("EXTRA_ARGS", DEFAULT_EXTRA_ARGS))
    if "--enforce-eager" not in extra.split():
        extra += " --enforce-eager"
    env = {**over, "EXTRA_ARGS": extra}
    cmd = " ".join(recipe_command(recipe))
    renv = {**recipe_env(recipe), **over}
    res: dict = {"recipe": target, "image": image, "date": time.strftime("%Y-%m-%d"),
                 "speculates": "--speculative-config" in cmd or renv.get("MTP", "0") not in ("0", ""),
                 "env": {k: v for k, v in os.environ.items() if k in ("GPU_UTIL", "MODELS")} | over}
    code = 0
    marker = Marker(census_dir)
    srv = Server(f"{recipe}+{overlay}", env)
    try:
        try:
            with srv as s:
                res["startup"] = s.startup_numbers()
                c = Census(s, marker)
                if warm:
                    c.walk("warm", 1, cmd)
                    marker.phase("idle")
                    outs = marker.outputs()
                    state, detail = hook_health(outs)
                    res["empty_module_share"] = round(empty_module_share(outs), 4)
                    print(f"{target}: hook {state} {detail}; launches without a module: "
                          f"{res['empty_module_share']:.1%}", flush=True)
                    if state != "ok":
                        res["hook_alive"] = state != "dead"
                        res["hook_error"] = detail
                        code = EXIT_HOOK_DEAD if state == "dead" else EXIT_HOOK_BROKEN
                        raise _Stop
                phases = c.walk("", 2, cmd)
                marker.phase("end")
                outs = marker.outputs()
                res["phases"] = phases
                res["hook_alive"] = any(row[3] for o in outs for row in o["counts"])
                merged = merge_outputs(outs)
                res["kernels"] = kernel_list(merged, rows)
                res["processes"] = merged["processes"]
                res["event_floor_ms"] = merged["event_floor_ms"]
                res["empty_module_share"] = round(empty_module_share(outs), 4)
                from smoke import npu_asked, npu_state

                res["npu"] = npu_state(s.logs(), npu_asked({**recipe_env(recipe), **over}))
                if c.errors:
                    res["request_errors"] = c.errors
                    code = EXIT_REQUEST
        except BaseException:
            # SIGTERM (SystemExit) while Server waits for /health skips its __exit__.
            srv._compose("down", "-t", "60", check=False)
            raise
    except _Stop:
        pass
    except RuntimeError as e:   # Server: exited during startup, or not healthy
        res["start_error"] = str(e)
        print(f"{target}: STARTFAIL: {str(e).splitlines()[0]}", flush=True)
        for ln in str(e).splitlines()[1:]:
            print(f"    {ln}", flush=True)
        code = 1
    except Exception as e:  # noqa: BLE001  (a bug, or a server that died mid-run)
        import traceback

        traceback.print_exc()
        res["error"] = repr(e)
        print(f"{target}: ERROR: {e!r}", flush=True)
        code = EXIT_REQUEST
    res.setdefault("kernels", [])
    res["exit"] = code
    (out_dir / f"{Path(recipe).stem}.json").write_text(json.dumps(res, indent=1))
    n = sum(1 for k in res["kernels"] if any(d["n"] for p, d in k["phases"].items() if p in PHASES))
    print(f"{target}: exit {code}, {len(res['kernels'])} kernels ({n} in p1-p5)", flush=True)
    return code


class _Stop(Exception):
    pass


def load_results(out_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))
            if "kernels" in json.loads(p.read_text())]


def write_matrix(out_dir: Path, rows: dict) -> Path:
    results = [r for r in load_results(out_dir) if r.get("phases")]
    path = out_dir / "matrix.md"
    path.write_text(render_matrix(results, rows))
    bad = unexpected(results, rows)
    print(f"matrix: {path} ({len(results)} recipes; {len(bad)} non-allowed (recipe, kernel) pairs)", flush=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="recipe.yaml[:ENV=VAL,...]")
    ap.add_argument("--out", default="/tmp/q4smoke/census", help="output directory (JSON per recipe, matrix.md)")
    ap.add_argument("--no-warm", action="store_true", help="skip the unmeasured warm-up pass")
    ap.add_argument("--render", metavar="DIR", help="only render DIR/matrix.md from the JSON files in DIR")
    ap.add_argument("--allowlist", action="store_true", help="print the allowlist (allowed + deferred patterns)")
    ap.add_argument("--check-rows", nargs="+", metavar="ROOT", help="rule coverage over @triton.jit names under ROOT dirs")
    ap.add_argument("--rows", default=str(ROWS_FILE))
    args = ap.parse_args()
    rows = load_rows(Path(args.rows))
    if args.allowlist:
        print(json.dumps(allowlist(rows), indent=1))
        return
    if args.check_rows:
        print(check_rows(args.check_rows, rows))
        return
    if args.render:
        write_matrix(Path(args.render), rows)
        return
    if not args.targets:
        ap.error("give recipe targets, or --render / --allowlist / --check-rows")

    # Own compose project and port: never touch another job's containers.
    common.PROJECT = os.environ.get("CENSUS_PROJECT", "strixcensus")
    common.PORT = int(os.environ.get("CENSUS_PORT", "18300"))
    # SIGTERM / SIGINT run the Server's `compose down` (the memory sampler stops a run this way).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = 0
    for t in args.targets:
        code = census_one(t, out_dir, rows, warm=not args.no_warm)
        worst = max(worst, code)
        if code in (EXIT_HOOK_DEAD, EXIT_HOOK_BROKEN):
            break   # every further recipe would load a model for nothing
    write_matrix(out_dir, rows)
    sys.exit(worst)


if __name__ == "__main__":
    main()
