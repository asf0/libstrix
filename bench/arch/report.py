# SPDX-License-Identifier: GPL-3.0-only
"""Tables over (Inventory, Verdicts, Timings) for the architecture profiler
(stdlib only: no torch, no GPU).

Every table is GitHub-markdown pipes with the columns padded, so it reads in
a terminal and pastes into a doc. The functions return text; the `*_data`
functions return the same content as plain dicts for --json.

Step budget. A step's time is the sum, over the in-budget text / draft layers,
of one call's time (Timing.*_us) times how many calls the step makes
(`multiplier`). What "a step of R rows" means, per family, follows how each
family module builds its batch:

    rows R         decode (1, 4, 16)      verify (other <= 16)   prefill (> 16)
    linear         R activation rows      R rows                 R rows
    moe            R tokens, one whole    R tokens               R tokens
                   expert pass a block
    attn           R sequences x 1 query  1 sequence x R queries 1 sequence, a chunk of R
                   at `depth`             at `depth`             queries on `depth` tokens
    mla            as attn (absorbed MQA over the latent cache; prefill per head)
    gdn            decode + gated_rmsnorm recoverssm_verify      chunk + conv + post_conv
                   for R sequences        (window of R tokens)   + gated_rmsnorm
    kda            decode + write_gate    verify + write_gate    conv + write_gate + chunk
                   + gated_rmsnorm        + gated_rmsnorm        + gated_rmsnorm
    mhc            route + aggregate + mix of one site for R rows (any regime)
    conv           R sequences            not timed              one sequence

Multiplier: Layer.calls_per_step (instances x loop passes) for every family
but MoE. A MoE Timing is a whole expert pass of one block for R tokens, so its
multiplier is the number of blocks a token passes, calls_per_step / top_k
(inventory sets calls_per_step = blocks x passes x top_k). The LM head
computes logits for the sampled positions only, so in a prefill chunk (one
sequence) it counts its 1-row time.

Where the plugin leaves a layer on vLLM's path and the strix column is empty
(GDN decode, KDA, MLA, mHC, LFM2.5 short convs), the stock time stands in for
the plugin's.
A layer with no time at a row count is listed under the budget as "not
timed" with its bytes, never counted as zero.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Any

from .schema import (
    DECODE_SEQS,
    ATTN,
    DECODE_MAX_ROWS,
    DRAFT,
    EMBED,
    FAMILY_ORDER,
    GDN,
    HIP,
    HIPBLASLT,
    INKLING,
    KDA,
    MHC,
    MLA,
    MOE,
    NORM,
    QSA,
    TEXT,
    TRITON,
    UNCLASSIFIED,
    VLLM,
    Inventory,
    Layer,
    Timing,
    Verdict,
)

# Paths that are not a libstrix HIP kernel.
NOT_HIP = (TRITON, HIPBLASLT, VLLM)
# Cell text longer than this is cut (verbose=True keeps it whole).
NOTE_WIDTH = 140
COMPONENT_ORDER = (TEXT, DRAFT, "vision", "audio")
# Where the families the bench does not parameterize are measured.
POINTERS = {
    QSA: "QSA: bench/kernels/qsa_union.py, qsa_indexer.py, qsa_sparse.py",
}
# Families whose layer is timed as several sub-ops (Timing.extra["sub_op"]).
SUBOP_FAMILIES = (GDN, KDA, MHC)
# Families timed per context depth and KV dtype.
DEPTH_FAMILIES = (ATTN, MLA)


# ---------------------------------------------------------------- formatting


def fmt_bytes(n: int | None) -> str:
    if n is None:
        return "-"
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    return f"{n / 1024:.1f} KiB"


def fmt_us(x: float | None) -> str:
    if x is None:
        return "-"
    if x >= 1000:
        return f"{x:,.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def fmt_ratio(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def _shape(shape) -> str:
    return "x".join(str(x) for x in shape) if shape else "-"


def _cut(text: str | None, verbose: bool, width: int = NOTE_WIDTH) -> str:
    if not text:
        return ""
    text = " ".join(str(text).split())
    if verbose or len(text) <= width:
        return text
    return text[: width - 3] + "..."


def table(headers: list[str], rows: list[list[Any]], right: tuple[int, ...] = ()) -> str:
    """A markdown pipe table with padded columns; `right` columns align right."""
    cells = [[str(c).replace("|", "\\|") for c in r] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(headers)]

    def line(cs: list[str]) -> str:
        return "| " + " | ".join(c.rjust(w[i]) if i in right else c.ljust(w[i]) for i, c in enumerate(cs)) + " |"

    sep = "| " + " | ".join("-" * (w[i] - 1) + ":" if i in right else "-" * w[i] for i in range(len(w))) + " |"
    return "\n".join([line(headers), sep] + [line(r) for r in cells])


def kind_of(rows: int) -> str:
    """'decode' | 'verify' | 'prefill' as the family modules build R rows."""
    if rows in DECODE_SEQS:
        return "decode"
    return "verify" if rows <= DECODE_MAX_ROWS else "prefill"


def regime_title(rows: int) -> str:
    k = kind_of(rows)
    if k == "decode":
        return f"decode, {rows} row{'s' if rows > 1 else ''} ({rows} sequence{'s' if rows > 1 else ''} x 1 token)"
    if k == "verify":
        return f"verify, {rows} rows (1 sequence x {rows} tokens)"
    return f"prefill chunk, {rows:,} rows (1 sequence)"


def _fam_rank(f: str) -> int:
    return FAMILY_ORDER.index(f) if f in FAMILY_ORDER else len(FAMILY_ORDER)


def label(t: Timing) -> str:
    """The results-DB label of a Timing: the layer key, '#sub_op' for the
    families timed by sub-op (GDN, KDA, mHC)."""
    sub = t.extra.get("sub_op") if t.family in SUBOP_FAMILIES else None
    return f"{t.layer_key}#{sub}" if sub else t.layer_key


# ---------------------------------------------------------------- rebuilding


def _from_dict(cls, d: dict[str, Any]):
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def timing_from_dict(d: dict[str, Any]) -> Timing:
    t = _from_dict(Timing, d)
    t.extra = dict(t.extra or {})
    return t


def verdict_from_dict(d: dict[str, Any]) -> Verdict:
    return _from_dict(Verdict, d)


def inventory_from_dict(d: dict[str, Any]) -> Inventory:
    layers = []
    for x in d.get("layers", []):
        layer = _from_dict(Layer, x)
        layer.shape = tuple(layer.shape or ())
        layers.append(layer)
    inv = _from_dict(Inventory, {**d, "layers": []})
    inv.layers = layers
    return inv


def timings_from_rows(rows: list[dict[str, Any]]) -> list[Timing]:
    """Timings back from results-DB rows (phase "arch"): each Timing was
    recorded as one row per metric, all carrying its dict in `extra`."""
    import json

    seen: dict[tuple, Timing] = {}
    for r in rows:
        if not r.get("extra"):
            continue
        key = (r["run_id"], r["label"], r["batch"], r["depth"], r["kv_dtype"])
        if key not in seen:
            seen[key] = timing_from_dict(json.loads(r["extra"]))
    return list(seen.values())


# ---------------------------------------------------------------- verdicts


def verdict_map(verdicts: list[Verdict]) -> dict[str, dict[str, Verdict]]:
    out: dict[str, dict[str, Verdict]] = defaultdict(dict)
    for v in verdicts:
        out[v.layer_key][v.regime] = v
    return out


def verdict_for(vmap: dict[str, dict[str, Verdict]], key: str, rows: int) -> Verdict | None:
    vs = vmap.get(key, {})
    return vs.get("decode" if rows <= DECODE_MAX_ROWS else "prefill") or vs.get("any")


def path_cell(v: Verdict | None, verbose: bool = False) -> str:
    """'kernel (hip)', or the backend and why no HIP kernel takes it."""
    if v is None:
        return "?"
    if v.backend == HIP:
        s = f"{v.kernel} (hip)"
        return s + (f": {_cut(v.reason, True)}" if verbose and v.reason else "")
    head = f"{v.kernel} ({v.backend})" if v.kernel else v.backend
    return head + (f": {_cut(v.reason, verbose)}" if v.reason else "")


def coverage_missing(inv: Inventory, verdicts: list[Verdict]) -> str | None:
    """The reason coverage gave for every layer when it could not load the
    kernel table or the plugin (no torch), else None."""
    skip = (UNCLASSIFIED, EMBED, "conv")
    ruled = {x.key for x in inv.layers if x.family not in skip}
    vs = [v for v in verdicts if v.layer_key in ruled]
    if not vs:
        return None
    reasons = {(v.backend, v.op, v.reason) for v in vs}
    if len(reasons) == 1:
        backend, op, reason = reasons.pop()
        if backend == "none" and op is None and reason and ("importable" in reason or "kernel table" in reason):
            return reason
    return None


# ---------------------------------------------------------------- inventory


def layer_table(
    inv: Inventory,
    verdicts: list[Verdict] | None,
    families: set[str] | None = None,
    verbose: bool = False,
) -> str:
    """One table per component (text, draft, vision, audio), rows in
    FAMILY_ORDER; unclassified rows go to `unclassified_section`."""
    vmap = verdict_map(verdicts or [])
    parts = []
    by_comp: dict[str, list[Layer]] = defaultdict(list)
    for x in inv.layers:
        if x.family == UNCLASSIFIED or (families and x.family not in families):
            continue
        by_comp[x.component].append(x)
    comps = sorted(by_comp, key=lambda c: COMPONENT_ORDER.index(c) if c in COMPONENT_ORDER else 9)
    for comp in comps:
        layers = sorted(by_comp[comp], key=lambda x: (_fam_rank(x.family), x.key))
        headers = ["family", "layer", "role", "count", "shape", "format", "bytes"]
        if verdicts is not None:
            headers += ["decode path", "prefill path"]
        headers.append("note")
        rows = []
        for x in layers:
            row = [x.family, x.key, x.role, x.count, _shape(x.shape), x.fmt, fmt_bytes(x.nbytes)]
            if verdicts is not None:
                vs = vmap.get(x.key, {})
                if "any" in vs and len(vs) == 1:
                    row += [path_cell(vs["any"], verbose), "(same)"]
                else:
                    row += [path_cell(vs.get("decode"), verbose), path_cell(vs.get("prefill"), verbose)]
            note = x.note
            if not x.in_budget and x.family not in (NORM, EMBED):
                note = "; ".join(p for p in ("not in the step budget", note) if p)
            row.append(_cut(note, verbose))
            rows.append(row)
        total = sum(x.nbytes for x in layers)
        parts.append(f"### {comp} layers ({len(layers)} rows, {fmt_bytes(total)})\n\n" + table(headers, rows, right=(3,)))
    return "\n\n".join(parts)


def unclassified_section(inv: Inventory, verbose: bool = False) -> str:
    xs = inv.by_family(UNCLASSIFIED)
    if not xs:
        return "### unclassified (0)\n\nEvery tensor matched a rule."
    rows = [[x.key, x.component, x.count, _shape(x.shape), x.fmt, fmt_bytes(x.nbytes), _cut(x.note, verbose)] for x in xs]
    head = f"### unclassified ({len(xs)} rows, {fmt_bytes(sum(x.nbytes for x in xs))})"
    return head + "\n\n" + table(["tensor", "component", "count", "shape", "dtype", "bytes", "note"], rows, right=(2,))


def notes_section(inv: Inventory, arch_notes: list[str] | None) -> str:
    out = []
    if arch_notes:
        out.append("Architecture notes:\n" + "\n".join(f"- {n}" for n in arch_notes))
    ck = inv.text_config.get("inventory_notes") or []
    if ck:
        out.append("Checkpoint notes:\n" + "\n".join(f"- {n}" for n in ck))
    return "\n\n".join(out)


def header_line(inv: Inventory) -> str:
    arch = inv.architectures[0] if inv.architectures else "?"
    q = inv.quant.get("quant_method") or "none"
    return f"## {inv.model}\n\n{arch}, {fmt_bytes(inv.total_bytes)}, quantization_config: {q}, {inv.path}"


def no_hip_layers(inv: Inventory, verdicts: list[Verdict]) -> dict[str, list[str]]:
    """In-budget layers whose path is not a HIP kernel, per regime."""
    vmap = verdict_map(verdicts)
    out: dict[str, list[str]] = {"decode": [], "prefill": []}
    for x in budget_layers(inv):
        for regime, rows in (("decode", 1), ("prefill", DECODE_MAX_ROWS + 1)):
            v = verdict_for(vmap, x.key, rows)
            if v is not None and v.backend != HIP:
                out[regime].append(x.key)
    return out


def summary_line(inv: Inventory, verdicts: list[Verdict] | None) -> str:
    fams = sorted({x.family for x in inv.layers if x.family != UNCLASSIFIED}, key=_fam_rank)
    fmts = sorted({x.fmt for x in budget_layers(inv)})
    unc = len(inv.by_family(UNCLASSIFIED))
    if verdicts is None:
        hip = "no HIP kernel: ? (no verdicts)"
    else:
        nh = no_hip_layers(inv, verdicts)
        hip = f"no HIP kernel: decode {len(nh['decode'])}, prefill {len(nh['prefill'])} of {len(budget_layers(inv))}"
    arch = inv.architectures[0] if inv.architectures else "?"
    return f"{inv.model} | {arch} | {','.join(fams)} | {','.join(fmts)} | {hip} | unclassified {unc}"


# ---------------------------------------------------------------- timings


def _speedup(t: Timing) -> float | None:
    return t.stock_us / t.strix_us if t.strix_us and t.stock_us else None


def _vs_floor(us: float | None, floor: float | None) -> float | None:
    return us / floor if us and floor else None


def _tflops(t: Timing) -> str:
    e = t.extra
    vals = [e.get("strix_tflops"), e.get("stock_tflops"), e.get("floor_tflops")]
    if any(v is not None for v in vals):
        return " / ".join("-" if v is None else f"{v:.1f}" for v in vals)
    flops = e.get("flops")
    if flops:
        us = [t.strix_us, t.stock_us]
        return " / ".join("-" if not u else f"{flops / (u * 1e-6) / 1e12:.1f}" for u in us)
    return ""


def timing_tables(timings: list[Timing], inv: Inventory | None = None, verbose: bool = False) -> str:
    """One table per family. speedup = stock / strix (> 1: strix faster);
    vs floor = strix / floor (1.00: at the floor)."""
    order = {x.key: i for i, x in enumerate(inv.layers)} if inv else {}
    by_fam: dict[str, list[Timing]] = defaultdict(list)
    for t in timings:
        by_fam[t.family].append(t)
    parts = []
    for fam in sorted(by_fam, key=_fam_rank):
        ts = sorted(
            by_fam[fam],
            key=lambda t: (order.get(t.layer_key, 1 << 30), t.layer_key, t.kv_dtype or "", t.depth or 0, t.rows,
                           str(t.extra.get("sub_op") or "")),
        )
        attn = fam in DEPTH_FAMILIES
        sub = any(t.extra.get("sub_op") for t in ts)
        tfl = any(_tflops(t) for t in ts)
        headers = ["layer", "rows"]
        if attn:
            headers += ["depth", "kv"]
        if sub:
            headers.append("sub_op")
        headers += ["strix us", "stock us", "floor us", "speedup", "vs floor"]
        if tfl:
            headers.append("TFLOPS strix/stock/floor")
        headers += ["kernel", "backend", "note"]
        rows = []
        for t in ts:
            r: list[Any] = [t.layer_key, t.rows or "-"]
            if attn:
                r += [f"{t.depth:,}" if t.depth else "-", t.kv_dtype or "-"]
            if sub:
                r.append(t.extra.get("sub_op") or "")
            floor = fmt_us(t.floor_us) + (f" ({t.floor_kind})" if t.floor_kind and t.floor_us is not None else "")
            r += [fmt_us(t.strix_us), fmt_us(t.stock_us), floor, fmt_ratio(_speedup(t)),
                  fmt_ratio(_vs_floor(t.strix_us, t.floor_us))]
            if tfl:
                r.append(_tflops(t))
            r += [t.strix_kernel or "", t.backend or "", _cut(t.note, verbose)]
            rows.append(r)
        right = tuple(i for i, h in enumerate(headers) if h in ("rows", "depth", "strix us", "stock us", "speedup", "vs floor"))
        parts.append(f"### {fam} ({len(ts)} cases)\n\n" + table(headers, rows, right=right))
    return "\n\n".join(parts)


def stream_header() -> str:
    return f"{'family':7s} {'rows':>6s} {'depth':>7s} {'kv':5s} {'strix us':>9s} {'stock us':>9s} {'floor us':>9s}  layer / kernel / note"


def stream_line(t: Timing) -> str:
    """One fixed-width line per Timing, for the bench to print as it runs."""
    kv = {"int8_per_token_head": "int8"}.get(t.kv_dtype or "", t.kv_dtype or "")
    head = (
        f"{t.family:7s} {t.rows or '-':>6} {(f'{t.depth}' if t.depth else ''):>7s} {kv:5s} "
        f"{fmt_us(t.strix_us):>9s} {fmt_us(t.stock_us):>9s} {fmt_us(t.floor_us):>9s}  {label(t)}"
    )
    # rows 0: a layer the bench lists but does not time; its note names the scripts
    tail = " ".join(p for p in (t.strix_kernel and f"[{t.strix_kernel}, {t.backend}]", _cut(t.note, not t.rows, 100)) if p)
    return head + (f"  {tail}" if tail else "")


# ---------------------------------------------------------------- budget


def budget_layers(inv: Inventory) -> list[Layer]:
    """The layers a token step runs through: in budget, text or draft."""
    return [
        x for x in inv.layers
        if x.in_budget and x.component in (TEXT, DRAFT) and x.family not in (NORM, EMBED, UNCLASSIFIED)
    ]


def multiplier(layer: Layer) -> int:
    """Calls a step makes of one Timing's unit (see the module docstring)."""
    if layer.family == MOE:
        top_k = layer.geometry.get("top_k")
        if top_k and layer.calls_per_step:
            return max(1, layer.calls_per_step // int(top_k))
        return layer.count
    return layer.calls_per_step or layer.count


def plugin_us(t: Timing) -> float | None:
    """The plugin-on time of a Timing: strix, or stock where the plugin
    leaves the layer on vLLM's path and the strix column is empty."""
    if t.strix_us is not None:
        return t.strix_us
    if t.backend == VLLM:
        return t.stock_us
    return None


def effective_rows(layer: Layer, rows: int) -> int:
    """The LM head of a prefill chunk computes the last token's logits only."""
    return 1 if layer.role == "lm_head" and kind_of(rows) == "prefill" else rows


class _Index:
    def __init__(self, timings: list[Timing]):
        self.by: dict[tuple[str, int], list[Timing]] = defaultdict(list)
        self.keys: dict[str, list[Timing]] = defaultdict(list)
        for t in timings:
            self.by[(t.layer_key, t.rows)].append(t)
            self.keys[t.layer_key].append(t)

    def units(self, layer: Layer, rows: int, depth: int | None, kv: str | None) -> list[Timing]:
        """A layer's Timings at one step: attention-like timings (Inkling 2
        attention and KV conv included) at the step's depth and KV dtype
        where they carry one."""
        ts = self.by.get((layer.key, effective_rows(layer, rows)), [])
        if layer.family == MLA:
            # The latent cache is bf16 whatever the KV dtype: its bf16 row
            # counts for every line (older runs also stored copies per dtype).
            return [t for t in ts if t.depth == depth and t.kv_dtype in (None, "bf16")]
        if layer.family in DEPTH_FAMILIES:
            return [t for t in ts if t.depth == depth and t.kv_dtype == kv]
        if layer.family == INKLING:
            return [t for t in ts if (t.depth is None or t.depth == depth)
                    and (t.kv_dtype is None or kv is None or t.kv_dtype == kv)]
        return ts


def _combos(inv: Inventory, timings: list[Timing], rows: int) -> list[tuple[int | None, str | None]]:
    deep = {t.layer_key for t in timings if t.depth}
    attn_keys = {x.key for x in budget_layers(inv)
                 if x.family in DEPTH_FAMILIES or (x.family == INKLING and x.key in deep)}
    if not attn_keys:
        return [(None, None)]
    here = {(t.depth, t.kv_dtype) for t in timings if t.layer_key in attn_keys and t.rows == rows and t.depth}
    if not here:
        here = {(t.depth, t.kv_dtype) for t in timings if t.layer_key in attn_keys and t.depth}
    return sorted(here, key=lambda c: (c[1] or "", c[0] or 0)) or [(None, None)]


def _why_untimed(idx: _Index, layer: Layer, rows: int, t: Timing | None) -> str:
    if t is not None and t.note:
        return _cut(t.note, False, 120)
    if layer.family in POINTERS:
        return "not parameterized; " + POINTERS[layer.family]
    if not idx.keys.get(layer.key):
        return "no Timing (family not benched, or filtered out)"
    return f"no Timing at {effective_rows(layer, rows)} rows"


def budget_data(inv: Inventory, timings: list[Timing]) -> list[dict[str, Any]]:
    """One entry per (row count, attention depth, KV dtype)."""
    idx = _Index(timings)
    layers = budget_layers(inv)
    fams = sorted({x.family for x in layers}, key=_fam_rank)
    out = []
    for rows in sorted({t.rows for t in timings if t.rows}):
        for depth, kv in _combos(inv, timings, rows):
            per = {f: {"strix_us": 0.0, "stock_us": 0.0, "stock_missing": 0, "timed": 0} for f in fams}
            floor, floor_missing, untimed = 0.0, 0, []
            for x in layers:
                m = multiplier(x)
                ts = idx.units(x, rows, depth, kv)
                if not ts:
                    untimed.append({"layer": x.key, "sub_op": None, "family": x.family, "bytes": x.nbytes,
                                    "reason": _why_untimed(idx, x, rows, None)})
                    continue
                for t in ts:
                    p = plugin_us(t)
                    if p is None:
                        untimed.append({"layer": x.key, "sub_op": t.extra.get("sub_op") if x.family in SUBOP_FAMILIES else None,
                                        "family": x.family, "bytes": x.nbytes, "reason": _why_untimed(idx, x, rows, t)})
                        continue
                    c = per[x.family]
                    c["strix_us"] += m * p
                    c["timed"] += 1
                    if t.stock_us is not None:
                        c["stock_us"] += m * t.stock_us
                    else:
                        c["stock_missing"] += 1
                    if t.floor_us is not None:
                        floor += m * t.floor_us
                    else:
                        floor_missing += 1
            total = sum(c["strix_us"] for c in per.values())
            for c in per.values():
                c["share"] = c["strix_us"] / total if total else None
            out.append({
                "rows": rows, "kind": kind_of(rows), "depth": depth, "kv_dtype": kv,
                "families": per,
                "strix_us": total,
                "stock_us": sum(c["stock_us"] for c in per.values()),
                "stock_missing": sum(c["stock_missing"] for c in per.values()),
                "floor_us": floor, "floor_missing": floor_missing,
                "not_timed": untimed,
            })
    return out


MULTIPLIER_NOTE = (
    "Each cell sums one call's time x the calls a step makes: Layer.calls_per_step "
    "(instances x loop passes) for linear, attention, MLA, GDN, Mamba2, KDA, mHC and conv layers; for MoE the "
    "blocks a token passes (calls_per_step / top_k), each Timing being a whole expert pass "
    "for the step's tokens; the LM head counts 1 row in a prefill chunk. Cells read "
    "`strix (share of the strix total) / stock`, microseconds; * = some layers have no stock "
    "time. Left out: sampling, embeddings, norms, residual adds, scheduler and Python time."
)


def budget_text(data: list[dict[str, Any]]) -> str:
    if not data:
        return "## Step budget\n\nNo timings."
    parts = ["## Step budget", MULTIPLIER_NOTE]
    by_rows: dict[int, list[dict]] = defaultdict(list)
    for d in data:
        by_rows[d["rows"]].append(d)
    for rows, ds in by_rows.items():
        fams = list(ds[0]["families"])
        headers = ["depth", "kv"] + fams + ["strix us", "stock us", "floor us", "not timed"]
        trs = []
        for d in ds:
            r: list[Any] = [f"{d['depth']:,}" if d["depth"] else "-", d["kv_dtype"] or "-"]
            for f in fams:
                c = d["families"][f]
                if not c["timed"]:
                    r.append("-")
                    continue
                share = f" ({c['share'] * 100:.0f}%)" if c["share"] is not None else ""
                star = "*" if c["stock_missing"] else ""
                r.append(f"{fmt_us(c['strix_us'])}{share} / {fmt_us(c['stock_us']) if c['stock_us'] else '-'}{star}")
            r += [fmt_us(d["strix_us"]), fmt_us(d["stock_us"]) + ("*" if d["stock_missing"] else ""),
                  fmt_us(d["floor_us"]) + ("*" if d["floor_missing"] else ""), len(d["not_timed"])]
            trs.append(r)
        parts.append(f"### {regime_title(rows)}\n\n" + table(headers, trs, right=tuple(range(2, len(headers)))))
        # not timed: one line per unit, with the (depth, kv) it is missing at
        # when that is not every line of the table
        miss: dict[tuple, dict] = {}
        for d in ds:
            for u in d["not_timed"]:
                k = (u["layer"], u["sub_op"])
                e = miss.setdefault(k, {**u, "at": []})
                e["at"].append((d["depth"], d["kv_dtype"]))
        if miss:
            lines = []
            for (key, sub), u in miss.items():
                at = ""
                if len(u["at"]) < len(ds):
                    at = " at " + ", ".join(f"{dp:,} {kv}" for dp, kv in u["at"] if dp)
                name = f"{key}#{sub}" if sub else key
                lines.append(f"- {name} ({u['family']}, {fmt_bytes(u['bytes'])}){at}: {u['reason']}")
            parts.append("Not timed:\n" + "\n".join(lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- gaps


def gap_data(inv: Inventory, verdicts: list[Verdict] | None, timings: list[Timing]) -> list[dict[str, Any]]:
    """Per row count: units ranked by multiplier x (strix - floor), the
    units without a floor, and every in-budget layer whose path is Triton,
    hipBLASLt or vLLM."""
    idx = _Index(timings)
    vmap = verdict_map(verdicts or [])
    out = []
    for rows in sorted({t.rows for t in timings if t.rows}):
        ranked, no_floor, no_hip = [], [], []
        for x in budget_layers(inv):
            m = multiplier(x)
            ts = idx.by.get((x.key, effective_rows(x, rows)), [])
            for t in ts:
                p = plugin_us(t)
                unit = {
                    "layer": x.key, "family": x.family, "multiplier": m,
                    "sub_op": t.extra.get("sub_op") if x.family in SUBOP_FAMILIES else None,
                    "depth": t.depth, "kv_dtype": t.kv_dtype, "rows": t.rows, "rows_asked": rows,
                    "strix_us": p, "floor_us": t.floor_us, "floor_kind": t.floor_kind,
                    "kernel": t.strix_kernel or (t.stock_kernel if t.strix_us is None else None),
                    "backend": t.backend,
                }
                if p is not None and t.floor_us is not None:
                    unit["gap_us"] = m * (p - t.floor_us)
                    unit["vs_floor"] = p / t.floor_us if t.floor_us else None
                    ranked.append(unit)
                elif p is not None:
                    no_floor.append(unit)
                if t.backend in NOT_HIP:
                    no_hip.append({**unit, "reason": None, "timed": p is not None})
            if not ts:
                v = verdict_for(vmap, x.key, rows)
                if v is not None and v.backend != HIP:
                    no_hip.append({
                        "layer": x.key, "family": x.family, "multiplier": m, "sub_op": None,
                        "depth": None, "kv_dtype": None, "rows": effective_rows(x, rows), "rows_asked": rows,
                        "strix_us": None, "floor_us": None, "floor_kind": None,
                        "kernel": v.kernel, "backend": v.backend, "reason": v.reason, "timed": False,
                    })
        ranked.sort(key=lambda u: -u["gap_us"])
        out.append({"rows": rows, "kind": kind_of(rows), "ranked": ranked, "no_floor": no_floor, "no_hip": no_hip})
    return out


def _unit_name(u: dict[str, Any]) -> str:
    name = u["layer"] + (f"#{u['sub_op']}" if u.get("sub_op") else "")
    if u.get("depth"):
        name += f" @{u['depth']:,} {u['kv_dtype']}"
    if u.get("rows") and u.get("rows_asked") and u["rows"] != u["rows_asked"]:
        name += f" ({u['rows']} row)"
    return name


def gap_text(data: list[dict[str, Any]], top: int = 0, verbose: bool = False) -> str:
    if not data:
        return ""
    parts = [
        "## Gap ranking",
        "Per row count, multiplier x (plugin time - floor), largest first: where kernel work pays. "
        "Attention lines are per (depth, KV dtype) and are alternatives, not a sum. "
        "Floors: `read` = bytes the call must move at the read bandwidth, `hipblaslt` = hipBLASLt "
        "bf16 on the same shape (prefill linears).",
    ]
    for d in data:
        rows = d["rows"]
        ranked = d["ranked"][:top] if top else d["ranked"]
        trs = [[_unit_name(u), u["multiplier"], fmt_us(u["strix_us"]), f"{fmt_us(u['floor_us'])} ({u['floor_kind']})",
                fmt_us(u["gap_us"]), fmt_ratio(u.get("vs_floor")), u["backend"] or "", u["kernel"] or ""] for u in ranked]
        sect = [f"### {regime_title(rows)}"]
        if trs:
            sect.append(table(["layer", "x", "us", "floor us", "x (us - floor)", "vs floor", "backend", "kernel"], trs,
                              right=(1, 2, 4, 5)))
            if top and len(d["ranked"]) > top:
                sect.append(f"({len(d['ranked']) - top} more; --top 0 lists all)")
        else:
            sect.append("No unit has both a time and a floor at this row count.")
        if d["no_floor"]:
            sect.append("No floor: " + ", ".join(f"{_unit_name(u)} {fmt_us(u['strix_us'])} us" for u in d["no_floor"]))
        if d["no_hip"]:
            nh = [[_unit_name(u), u["backend"] or "", u["kernel"] or "",
                   fmt_us(u["strix_us"]) if u["timed"] else "not timed",
                   fmt_us(u["floor_us"]), fmt_ratio(_vs_floor(u["strix_us"], u["floor_us"])),
                   _cut(u.get("reason"), verbose)] for u in d["no_hip"]]
            sect.append("No HIP kernel:\n\n" + table(["layer", "backend", "kernel", "us", "floor us", "vs floor", "reason"],
                                                     nh, right=(3, 4, 5)))
        parts.append("\n\n".join(sect))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- check line


def _kv_norm(kv: str | None) -> str:
    return "int8_per_token_head" if kv and kv.startswith("int8") else "bf16"


def check_data(budget: list[dict[str, Any]], measured: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Predicted 1-row decode step against the newest measured plugin-on
    decode_ms (results-DB rows, phase "decode", batch 1)."""
    rows = [r for r in measured if r.get("batch") in (1, None) and r.get("value")]
    if not rows:
        return None
    m = rows[-1]
    cands = [d for d in budget if d["rows"] == 1 and d["strix_us"]]
    if not cands:
        return None
    mkv = _kv_norm(m.get("kv_dtype"))
    same = [d for d in cands if d["kv_dtype"] in (None, mkv)] or cands
    md = m.get("depth") or 0
    pick = min(same, key=lambda d: abs((d["depth"] or md) - md))
    pred_ms = pick["strix_us"] / 1000
    return {
        "predicted_ms": pred_ms, "depth": pick["depth"], "kv_dtype": pick["kv_dtype"],
        "not_timed": len(pick["not_timed"]),
        "measured_ms": m["value"], "measured_depth": m.get("depth"), "measured_kv_dtype": m.get("kv_dtype"),
        "measured_commit": (m.get("git_commit") or "?")[:8] + ("+" if m.get("git_dirty") else ""),
        "measured_at": m.get("started_at"), "measured_label": m.get("label"),
        "ratio": pred_ms / m["value"] if m["value"] else None,
    }


def check_text(c: dict[str, Any] | None) -> str:
    if not c:
        return ""
    at = f"depth {c['depth']:,}, {c['kv_dtype']}" if c["depth"] else "no attention"
    md = f"depth {c['measured_depth']:,}" if c["measured_depth"] else "depth ?"
    s = (
        f"Check: predicted 1-row decode step {c['predicted_ms']:.2f} ms ({at}) against measured "
        f"{c['measured_ms']:.2f} ms (profile_model, commit {c['measured_commit']}, {md}, "
        f"{c['measured_kv_dtype']}, {c['measured_at']}): predicted / measured {fmt_ratio(c['ratio'])}. "
        "The synthetic sum leaves out sampling, small norms, embeddings, scheduler and Python time"
    )
    if c["not_timed"]:
        s += f", and {c['not_timed']} layers it did not time"
    return s + "."


# ---------------------------------------------------------------- whole report


def report_text(
    inv: Inventory | None,
    verdicts: list[Verdict] | None,
    timings: list[Timing],
    measured: list[dict[str, Any]] | None = None,
    top: int = 0,
    verbose: bool = False,
) -> str:
    parts = []
    if timings:
        parts.append("## Timings\n\n" + timing_tables(timings, inv, verbose))
    if inv is None:
        parts.append("No inventory (pass --checkpoint DIR): the step budget and the gap ranking need the layer counts.")
        return "\n\n".join(parts)
    b = budget_data(inv, timings)
    parts.append(budget_text(b))
    parts.append(gap_text(gap_data(inv, verdicts, timings), top, verbose))
    c = check_text(check_data(b, measured or []))
    if c:
        parts.append(c)
    return "\n\n".join(p for p in parts if p)


def report_dict(
    inv: Inventory | None,
    verdicts: list[Verdict] | None,
    timings: list[Timing],
    measured: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"timings": [t.to_dict() for t in timings]}
    if inv is not None:
        b = budget_data(inv, timings)
        out.update(
            model=inv.model,
            inventory=inv.to_dict(),
            verdicts=[v.to_dict() for v in verdicts or []],
            budget=b,
            gaps=gap_data(inv, verdicts, timings),
            check=check_data(b, measured or []),
        )
    return out
